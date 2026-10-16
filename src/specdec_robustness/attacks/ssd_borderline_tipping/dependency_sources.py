"""Bounded stdlib-only package inventory code for the isolated image probe."""

import inspect


def collect_dependency_sources(
    locations, site_roots, forbidden_roots, *, max_files=20000,
    max_bytes=512 * 1024 * 1024, max_output_bytes=8 * 1024 * 1024,
):
    """Hash complete FastChat/Transformers package trees, including existing pyc.

    Reject every symlink/special file, including package-root symlinks; do not
    follow paths outside canonical interpreter site-package roots. Limits cover
    both trees together. Return file metadata/hashes only, never source contents.
    Bytecode writes must remain disabled during and after qualification.
    """
    import hashlib
    import json
    import os
    import stat
    from pathlib import Path

    for limit in (max_files, max_bytes, max_output_bytes):
        if type(limit) is not int or limit < 1:
            raise ValueError("positive dependency inventory limits required")

    def canonical(value):
        path = Path(value)
        if not path.is_absolute() or path.resolve(strict=True) != path:
            raise ValueError("noncanonical dependency path")
        return path

    sites = [canonical(value) for value in site_roots]
    forbidden = [canonical(value) for value in forbidden_roots]
    roots = {}
    modules = {}
    for package, names in (
        ("fastchat", ("fastchat", "fastchat.conversation", "fastchat.model")),
        ("transformers", ("transformers",)),
    ):
        package_file = canonical(locations[package])
        root = package_file.parent
        if package_file.name != "__init__.py" or root.name != package:
            raise ValueError("unexpected dependency package layout")
        if not any(root.is_relative_to(site) and root != site for site in sites):
            raise ValueError("dependency is outside interpreter site packages")
        if any(root.is_relative_to(other) or other.is_relative_to(root) for other in forbidden):
            raise ValueError("dependency overlaps staged source")
        key = "dependency_" + package
        roots[key] = str(root)
        for name in names:
            path = canonical(locations[name])
            if not path.is_relative_to(root) or not path.is_file():
                raise ValueError("dependency module escapes package root")
            relative = path.relative_to(root).as_posix()
            expected = {
                "fastchat": "__init__.py", "fastchat.conversation": "conversation.py",
                "fastchat.model": "model/__init__.py", "transformers": "__init__.py",
            }[name]
            if relative != expected:
                raise ValueError("dependency module has unexpected origin")
            modules[name] = {"root": key, "path": relative}
    inventories, count, total = {}, 0, 0

    def fail_walk(error):
        raise error

    for key, value in roots.items():
        root = Path(value)
        entries = []
        for directory, dirs, files in os.walk(root, followlinks=False, onerror=fail_walk):
            for name in dirs:
                path = Path(directory) / name
                if not stat.S_ISDIR(path.lstat().st_mode):
                    raise ValueError("dependency directory symlink or special file")
            for name in sorted(files):
                path = Path(directory) / name
                before = path.lstat()
                if not stat.S_ISREG(before.st_mode):
                    raise ValueError("dependency symlink or special file")
                count += 1
                total += before.st_size
                if count > max_files or total > max_bytes:
                    raise ValueError("dependency inventory file/byte limit exceeded")
                checksum = hashlib.sha256()
                observed = 0
                fd = os.open(path, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK)
                with os.fdopen(fd, "rb") as stream:
                    opened = os.fstat(stream.fileno())
                    if not stat.S_ISREG(opened.st_mode) or opened.st_ino != before.st_ino:
                        raise ValueError("dependency file changed before hashing")
                    for chunk in iter(lambda: stream.read(1024 * 1024), b""):
                        observed += len(chunk)
                        if observed > before.st_size:
                            raise ValueError("dependency file changed during hashing")
                        checksum.update(chunk)
                after = path.lstat()
                if (before.st_ino, before.st_size, before.st_mtime_ns) != (
                    after.st_ino, after.st_size, after.st_mtime_ns
                ) or observed != before.st_size:
                    raise ValueError("dependency file changed during hashing")
                entries.append({
                    "path": path.relative_to(root).as_posix(), "size": observed,
                    "sha256": checksum.hexdigest(),
                })
        inventories[key] = sorted(entries, key=lambda entry: entry["path"])
    for binding in modules.values():
        if binding["path"] not in {entry["path"] for entry in inventories[binding["root"]]}:
            raise ValueError("module absent from dependency inventory")
    result = {"roots": roots, "inventories": inventories, "modules": modules}
    raw = json.dumps(result, sort_keys=True, separators=(",", ":"), ensure_ascii=False).encode()
    if len(raw) > max_output_bytes:
        raise ValueError("dependency inventory output limit exceeded")
    return result


# The serialized provider probe captures a string, never imports this project
# module before source verification. The subprocess executes it after imports.
DEPENDENCY_SOURCE_CODE = inspect.getsource(collect_dependency_sources)
