# Changelog

## 0.1.1

- `SumToZeroExample` now sums the pivot weights from the end and carries
  the rounding error into the next effect. This preserves small effects
  that could disappear when large weights cancel. The new order can change
  the last digits of other results. With no free coordinates, the transform
  now returns `[0.0]` instead of indexing an empty vector.
