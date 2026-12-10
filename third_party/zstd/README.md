# Zstandard 1.5.7

Aero builds the Zstandard C library from the [upstream v1.5.7 source release](https://github.com/facebook/zstd/releases/download/v1.5.7/zstd-1.5.7.tar.gz) under its [BSD license](LICENSE). The release archive has SHA-256 `eb33e51f49a15e023950cd7825ca74a4a2b43db8354825ac24fc1b7ee09e6fa3`.

To reproduce `zstd.c`, run the upstream generator from the extracted archive.

```sh
cd build/single_file_libs
python3 combine.py -r ../../lib -x legacy/zstd_legacy.h -o zstd.c zstd-in.c
```

Copy `zstd.c`, the public headers `lib/zstd.h` and `lib/zstd_errors.h`, and the root `LICENSE` from the release. Preserve the license with binary distributions.
