#!/usr/bin/env python3
"""Enforce: modules.json versions == CMake GV_MODULE_VERSION declarations,
every runtime module has an independent target, semver shape, deps exist.

Repo-specific superset of the canonical generic checker in
GameVerse-Tools/tools/check_modules.py (CMake/header checks are
Engine-only); keep the shared rules in sync with the canonical copy.
"""
import json, re, sys, pathlib
root = pathlib.Path(__file__).resolve().parent.parent
manifest = json.loads((root / "modules.json").read_text())
mods = {m["name"]: m for m in manifest["modules"]}
errors = []
for m in manifest["modules"]:
    if not re.fullmatch(r"\d+\.\d+\.\d+", m["version"]):
        errors.append(f"{m['name']}: bad semver {m['version']}")
    for d in m["dependsOn"]:
        if d not in mods:
            errors.append(f"{m['name']}: unknown dependency {d}")
cmake = (root / "runtime/CMakeLists.txt").read_text()
declared = dict(re.findall(r"gv_runtime_module\((\w+)\s+(\d+\.\d+\.\d+)", cmake))
for name, ver in declared.items():
    key = f"runtime-{name}"
    if key not in mods:
        errors.append(f"{key}: in CMake but not modules.json")
    elif mods[key]["version"] != ver:
        errors.append(f"{key}: CMake {ver} != modules.json {mods[key]['version']}")
for key in mods:
    if key.startswith("runtime-") and key[8:] not in declared:
        errors.append(f"{key}: in modules.json but no CMake target")
ver_hpp = (root / "engine/include/gv/version.hpp").read_text()
if f'#define GV_ENGINE_VERSION "{manifest["engineVersion"]}"' not in ver_hpp:
    errors.append("engineVersion != gv/version.hpp")
print("\n".join(errors) if errors else
      f"modules OK: {len(mods)} modules, engine {manifest['engineVersion']}, "
      f"tags like runtime-physics/v{mods['runtime-physics']['version']}")
sys.exit(1 if errors else 0)
