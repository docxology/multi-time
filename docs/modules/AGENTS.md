# Multi-Time module reference

- Map each module page to its matching [subpackage](../../src/multi_time/)
  and [test directory](../../tests/). Include public exports and any
  compatibility facade in the file table.
- Verify callable signatures, defaults, and registry keys against the
  subpackage. Check optional extras against the [project metadata](../../pyproject.toml).
- Keep the [module index](README.md), [public API reference](../api_reference.md),
  and [implementation notes](../implementation/README.md) aligned when a
  documented public interface changes.
