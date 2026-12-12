# Research capsules

Lispyn 0.46 supports existing schema-1 capsules and opt-in schema 2.

```bash
lispyn capsule study.hy study-executed.ipynb -o study.zip --reproducible \
  --lockfile requirements.lock --dataset train=training.csv \
  --git-commit FULL_COMMIT_ID --checkpoint model.pt
lispyn verify-capsule study.zip --json
lispyn reproduce study.zip -o restored
```

All optional inputs must be explicitly provided. Replace FULL_COMMIT_ID with a full hexadecimal Git commit ID. A lockfile is user-supplied; review and generate it from the actual training environment. The packaging-time environment and architecture are recorded, not asserted to be the original training environment. Dataset content is streamed to SHA-256; only the identifier, hash and byte count are stored. Checkpoints (up to 64 MiB) are copied as opaque bytes, never loaded; they may contain sensitive data or unsafe serialized objects. The source, notebook and optional run JSON retain existing integrity checks. RO-Crate 1.1 JSON-LD metadata describes the included files for archival workflows such as Zenodo; no automatic upload or formal RO-Crate conformance certification.

Restoration verifies all member hashes and writes only known paths into a new directory; it never installs dependencies, loads a checkpoint or runs code. Review the archive, recreate the environment using the supplied lockfile, obtain the datasets and independently verify their hashes, then run the reviewed notebook or source manually. Relative paths may require adjustment. Hashes detect corruption but do not authenticate authorship; external detached signatures can be used, but signature creation/verification is not included. Reproducibility is not guaranteed by a capsule.


## Verify external datasets

In 0.47 and later, pass all declared dataset IDs and local files to verify their byte counts and SHA-256 digests against the capsule:

```bash
lispyn verify-capsule study.zip --dataset train=training.csv --json
```

Repeat the option for multiple datasets. Missing, unknown, duplicate or changed datasets fail verification. With no dataset options, only archive members are verified.

From 0.48 onward, the notebook source digest covers exact source bytes (including Windows line endings), and the environment record includes installed Lispyn, notebook and plotting dependencies. Old notebooks whose hashes were computed from normalized line endings may need to be rebuilt and executed again.
