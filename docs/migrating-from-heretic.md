# Migrating from Heretic to Oathburn

Oathburn 2.2.0 is a drop-in replacement for Heretic 2.x. Most setups only need
a new install command.

## Install

```sh
pip uninstall heretic-llm   # optional, see "Third-party plugins" below
pip install -U oathburn
```

## What changes

| Heretic | Oathburn |
| :------ | :------- |
| `pip install heretic-llm` | `pip install oathburn` |
| `heretic <model>` | `oathburn <model>` |
| `HERETIC_CONFIG_FILE` | `OATHBURN_CONFIG_FILE` (the old name still works) |
| `HERETIC_<SETTING>` environment variables | `OATHBURN_<SETTING>` (the old prefix still works) |
| `heretic.<module>.<Class>` plugin paths | `oathburn.<module>.<Class>` (the old paths still work) |
| Default upload name `<model>-heretic` | `<model>-oathburn` |
| Upload tag `heretic` | `oathburn` |

When both an `OATHBURN_` and a `HERETIC_` variable set the same option, the
`OATHBURN_` one wins.

## Configuration files

Heretic 2.x configuration files work unchanged. Built-in plugin paths are
rewritten when the file is read, so a configuration containing

```toml
modifiers = [
    { plugin = "heretic.modifiers.ara.ARA" },
]
```

runs the same modifier as `oathburn.modifiers.ara.ARA`. Configuration files
written by Oathburn (for example in a `reproduce` folder) use the new names.

Heretic 1.x configuration files need the changes in the
[1.x to 2.x migration guide](migration_v1_to_v2.md) first.

## Third-party plugins

Plugins written for Heretic usually `import heretic...`. Oathburn resolves
those imports to its own modules, so the plugin loads unchanged and its classes
are the same as Oathburn's.

This only happens when the original `heretic-llm` package is **not** installed
in the same environment. If it is, `import heretic` loads real Heretic, and a
plugin built on Heretic's base classes won't be accepted by Oathburn. Either
uninstall `heretic-llm` or change the plugin's imports to `oathburn`.

The plugin API is otherwise unchanged. For example, plugins still receive the
global settings as `heretic_settings`.

## Reproducible models

`oathburn --reproduce reproduce.json` accepts manifests made by Heretic as well
as by Oathburn. Manifests made by Heretic are compared against Oathburn in a
single "Abliteration tool" row, flagged as a high-severity mismatch rather than
a critical one: Oathburn 2.2.0 is Heretic 2.1.0 plus fixes, so most models
reproduce closely, but some fixes (for example to the Chain-of-Thought response
prefix) can change results byte for byte.

`oathburn --collect-reproducibles <folder>` collects public manifests tagged
`oathburn` and those tagged `heretic`.

## Study checkpoints

Oathburn keeps Heretic's Optuna study name, so an interrupted Heretic run can
be resumed with Oathburn from the same checkpoint directory.
