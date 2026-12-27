::: {#tbl-platforms}
Table: Where the data of insbench 1.0.0 were generated again and compared. G2 and G5 are gates of the release: runs of GitHub Actions on the tagged commit `814fdd4`, on the machines `ubuntu-24.04`, `macos-15`, `windows-2025`. The three local checks were made before the release, on commit `43d37a8`; they do not stand in for a gate.

| Check | System | Python | numpy | What was compared | Result |
| -------- | ----------------- | ---------- | ------------- | ---------------------------------- | ------------------ |
| G2 | Linux, macOS, Windows | 3.11 | 2.1 (lowest) | every golden snapshot and the frozen digests of version 1 | green |
| G2 | Linux, macOS, Windows | 3.13 | 2.2, 2.3, 2.4 | every golden snapshot and the frozen digests of version 1 | green |
| G2 | Linux, macOS, Windows | 3.14 | 2.5 (newest) | every golden snapshot and the frozen digests of version 1 | green |
| G5 | Linux, macOS, Windows | 3.11, 3.14 | 2.1, 2.5 | the 48 open tasks of `suite-2027.1` built again; the digest of every column against the manifest | green, 0 mismatches |
| G5 | Linux | 3.12.15 | 2.5.3 | the 72 hidden tasks of `suite-2027.1` built again; the digest of every column against the manifest | green, 0 mismatches |
| local 1 | macOS on arm64 | 3.11 | 2.1.0 | the whole fast suite | 7271 passed, 164 skipped |
| local 2 | macOS on arm64 | 3.13 | 2.2, 2.3, 2.4 | the frozen-data tests | 444 passed on each |
| local 3 | macOS, x86-64 build under emulation | 3.12 | 2.5.5 | the frozen-data tests | 444 passed |
:::

The runs: [51879718363](https://github.com/sobsobsobsobsob/insbench/actions/runs/51879718363) for G2, [51879718353](https://github.com/sobsobsobsobsob/insbench/actions/runs/51879718353) for the open tasks of G5 and [51879782890](https://github.com/sobsobsobsobsob/insbench/actions/runs/51879782890) for the hidden ones.
