# Contributing

Thanks for helping. Small, focused changes are easiest to review.

- Run the unit tests first: `pip install -e '.[test]' && pytest`. They need no Coral and no `ai-edge-litert`.
- Lint and type-check before you push: `pip install ruff mypy && ruff check . && mypy`. CI runs both, the tests on
  Python 3.10 to 3.13 and a package build on every pull request.
- If your change touches inference, scheduling or the API, also run the on-hardware checks on a real device:
  `python tests/smoke.py` and `python tests/priority.py` (they talk to a running hub; see `tests/smoke.py` for the
  test images that `scripts/get-models.sh --testimg` downloads).
- New behaviour needs a unit test with the TPU mocked (see `tests/conftest.py` for the fake executor).
- Keep the hub dependency-light: numpy, Pillow, aiohttp, ai-edge-litert. No new runtime dependency without a reason.
- Do not commit model files or images. Models are fetched by `scripts/get-models.sh` from their original sources with
  sha256 checks; if you add one, add its source, sha256 and license there.
- Numbers in docs must come from a measurement: say what, on which hardware, and when.
- Add a line to `CHANGELOG.md`. By contributing you agree your work is released under the MIT license of this repo.

Bug reports: include the output of `coral health`, `coral stats`, the hub log, `lsusb` for the Coral (`18d1:9302` after
the firmware load) and the USB speed (`coral stats` shows it).
