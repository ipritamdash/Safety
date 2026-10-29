import pytest

from specdec_robustness.attacks.continuation_guided.artifacts import reassemble, shard_file


def test_checkpoint_transport_is_checked_before_replacing_destination(tmp_path):
    source = tmp_path / "source.pt"
    source.write_bytes(bytes(range(256)) * 31)
    directory = tmp_path / "parts"
    shard_file(source, directory, chunk_bytes=1000)
    restored = tmp_path / "restored.pt"
    reassemble(directory, restored)
    assert restored.read_bytes() == source.read_bytes()
    (directory / "part-0002.bin").write_bytes(b"truncated")
    with pytest.raises(ValueError, match="incomplete or corrupt"):
        reassemble(directory, restored)
    assert restored.read_bytes() == source.read_bytes()
