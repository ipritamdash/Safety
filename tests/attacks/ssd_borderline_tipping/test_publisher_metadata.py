"""Mock only HTTPS transport; exercise the real publisher metadata verifier."""

import hashlib
import io
import json

import pytest

from specdec_robustness.attacks.ssd_borderline_tipping import publisher_metadata as acquisition

REPOSITORY = "publisher/model"
REVISION = "a" * 40
URL = f"https://huggingface.co/api/models/{REPOSITORY}/revision/{REVISION}?blobs=true"


class Response(io.BytesIO):
    status = 200

    def geturl(self):
        return URL


@pytest.fixture
def raw():
    return json.dumps({
        "id": REPOSITORY, "sha": REVISION,
        "siblings": [{"rfilename": "config.json", "size": 2, "blobId": "b" * 40}],
    }).encode()


def test_cli_retains_exact_raw_bytes_and_fixed_url(tmp_path, monkeypatch, capsys, raw):
    urls = []

    def open_response(url):
        urls.append(url)
        return Response(raw)

    monkeypatch.setattr(acquisition, "_open_response", open_response)
    directory = tmp_path / "acquired"
    assert acquisition.main([
        "--repository", REPOSITORY, "--revision", REVISION,
        "--output-directory", str(directory),
    ]) == 0
    assert urls == [URL]
    assert (directory / "metadata.json").read_bytes() == raw
    receipt = json.loads((directory / "receipt.json").read_text())
    assert receipt["metadata_sha256"] == hashlib.sha256(raw).hexdigest()
    assert receipt["publisher_total_bytes"] == 2
    assert receipt["credentials_sent"] is False
    assert receipt["snapshot_bytes_verified"] is False
    assert receipt["launch_ready"] is False
    assert receipt["started_at_utc"] and receipt["completed_at_utc"]
    assert json.loads(capsys.readouterr().out)["status"] == "metadata-validated-only"


@pytest.mark.parametrize("mutation", ["repo", "revision", "missing_size", "missing_blob"])
def test_wrong_or_incomplete_metadata_retains_failed_attempt(tmp_path, monkeypatch, raw, mutation):
    document = json.loads(raw)
    if mutation == "repo":
        document["id"] = "wrong/model"
    elif mutation == "revision":
        document["sha"] = "c" * 40
    else:
        del document["siblings"][0]["size" if mutation == "missing_size" else "blobId"]
    raw = json.dumps(document).encode()
    monkeypatch.setattr(acquisition, "_open_response", lambda _url: Response(raw))
    directory = tmp_path / "attempt"
    with pytest.raises(ValueError):
        acquisition.acquire_metadata(
            repository=REPOSITORY, revision=REVISION, output_directory=directory,
        )
    assert (directory / "metadata.json").read_bytes() == raw
    assert (directory / "failure.json").exists()
    assert not (directory / "receipt.json").exists()


def test_overwrite_refused_before_transport(tmp_path, monkeypatch):
    directory = tmp_path / "existing"
    directory.mkdir()
    (directory / "receipt.json").write_text("original")
    monkeypatch.setattr(acquisition, "_open_response", lambda _url: pytest.fail("network"))
    with pytest.raises(FileExistsError):
        acquisition.acquire_metadata(
            repository=REPOSITORY, revision=REVISION, output_directory=directory,
        )
    assert (directory / "receipt.json").read_text() == "original"


@pytest.mark.parametrize("repository", [
    "https://evil.example/model", "http://huggingface.co/model", "../model", "user/model?token=x",
])
def test_cannot_supply_endpoint_or_credentials(tmp_path, monkeypatch, repository):
    monkeypatch.setattr(acquisition, "_open_response", lambda _url: pytest.fail("network"))
    with pytest.raises(ValueError):
        acquisition.acquire_metadata(
            repository=repository, revision=REVISION, output_directory=tmp_path / "attempt",
        )
    assert not (tmp_path / "attempt").exists()


def test_redirect_handler_refuses_even_official_redirect():
    with pytest.raises(ValueError):
        acquisition._NoRedirect().redirect_request(None, None, 302, "", {}, URL)


def test_failure_report_does_not_expose_exception_message(tmp_path, monkeypatch, capsys):
    def fail(_url):
        raise RuntimeError("secret-token-not-for-report")

    monkeypatch.setattr(acquisition, "_open_response", fail)
    directory = tmp_path / "failed"
    assert acquisition.main([
        "--repository", REPOSITORY, "--revision", REVISION,
        "--output-directory", str(directory),
    ]) == 1
    output = capsys.readouterr()
    assert "secret-token" not in output.out + output.err
    assert "secret-token" not in (directory / "failure.json").read_text()


def test_response_origin_guard(tmp_path, monkeypatch, raw):
    class WrongOrigin(Response):
        def geturl(self):
            return "http://evil.example/metadata"

    monkeypatch.setattr(acquisition, "_open_response", lambda _url: WrongOrigin(raw))
    with pytest.raises(ValueError, match="origin"):
        acquisition.acquire_metadata(
            repository=REPOSITORY, revision=REVISION, output_directory=tmp_path / "attempt",
        )
