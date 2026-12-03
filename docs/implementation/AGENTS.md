# Multi-Time implementation notes

- Update the [source layout](source-layout.md) when files move and check the
  [package layout](package-layout.md) against the top-level [Python exports](../../src/multi_time/__init__.py).
- Check examples against the implementation and relevant
  [subpackage tests](../../tests/). Update the matching [module reference](../modules/README.md)
  when a public signature, registry entry, or behavior changes.
- For pipeline outputs, check the [result class](../../src/multi_time/pipeline/__init__.py)
  and the [serialized schema](../technical/schema_and_api.md#pipelineresult).
  Document which fields are available on the Python result and which are written to JSON.
