# Package format (.gvpkg)

Binary, versioned, hash-verified. Header + sections + SHA-256 +
declarations + index + raw assets + trailer. The C++ reader
(`gv/gvpkg.hpp`, `gv/runtime/package.hpp`) is zero-copy and
bounds-checked; path traversal is rejected; a hash mismatch fails
closed. Cloud delivery supports Range/resume (`gv/cloud_download.hpp`).
Packages declare their minimum engine version and carry **all** game
rules, formulas and assets — the engine supplies none.
