# Changelog

All notable changes to `rlgym-lunar-lander`, in the [Keep a Changelog](https://keepachangelog.com/en/1.1.0/) format. Versions follow [semantic versioning](https://semver.org/).

## [1.0.0] - 2027-01-01

The API is now stable: a change that breaks existing code will only come with a new major version.

### Added

- The MIT license.

### Removed

- `human_player.keyboard_mapper`. It needed `rlgym-debugger` and `keyboard`, which the package never installed.
- `swig` from the `render` extra: rendering does not use it.

## [0.1.0] - 2027-01-01

First release on PyPI.

[1.0.0]: https://pypi.org/project/rlgym-lunar-lander/1.0.0/
[0.1.0]: https://pypi.org/project/rlgym-lunar-lander/0.1.0/
