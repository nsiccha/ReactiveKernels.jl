class PreparedData(collections.abc.Mapping):
    """The prepared data by name: what `prepare_data` and the layout functions return.

    It reads like a dict (`prepared["x"]`, `.get`, `.items()`, `f(u, **prepared)`)
    and `dict(prepared)` gives a plain dict of the same values. It cannot be
    changed in place: build a new one with `PreparedData({**prepared, name: value})`.

    As a JAX pytree its leaves are one flat array per dtype, which hold every
    NumPy array and scalar, followed by any other value as its own leaf (a JAX
    array keeps its device). A static value (an integer that sets a shape, a
    string or an array of strings) is part of its structure, not a leaf, so a
    new one traces a jitted function again. A Python number that `PREPARED` declares a scalar
    is held at that dtype too: reading it gives the Python number, rounded to
    the declared width, and inside a traced function it is a scalar of that
    dtype rather than a weakly typed one. A number the declared dtype cannot
    hold stays its own leaf. Passing it to a jitted function costs a few leaves
    however many arrays it holds, and the function reads each value as a static
    slice of its array. A value of two or more dimensions is read with the
    row-major layout an argument has (`with_layout_constraint`): unpinned, the
    reshape of a slice leaves its layout to XLA, whose choice under `vmap` over
    many chains slowed the computations reading it (snag
    `packed-preparedd-20adb5a4`). `jax.device_put` and `jax.tree_util.tree_map`
    keep it packed.
    """

    __slots__ = ("_buffers", "_others", "_layout", "_index", "_values")

    def __init__(self, values=(), scalars=None, /, **named):
        values = dict(values, **named)
        names = tuple(values)
        if scalars is None:
            scalars = globals().get("_RK_PREPARED_SCALARS", {})
        pairs, tree = jax.tree_util.tree_flatten_with_path(values)
        groups, spec, others = {}, [], []
        for path, leaf in pairs:
            python = None
            if type(leaf) in (bool, int, float, complex) and len(path) == 1:
                packed = _rk_pack_number(leaf, scalars.get(getattr(path[0], "key", None)))
                if packed is not None:
                    leaf, python = packed, type(leaf)
            if isinstance(leaf, (np.ndarray, np.generic)) and leaf.dtype.kind in "biufc":
                array = np.asarray(leaf)
                group = groups.setdefault(array.dtype, [])
                offset = sum(part.size for part in group)
                group.append(array.reshape(-1))
                spec.append((array.dtype, offset, array.shape, isinstance(leaf, np.generic), python))
            else:
                spec.append(len(others))
                others.append(leaf)
        dtypes = tuple(groups)
        buffers = []
        for dtype in dtypes:
            buffer = np.concatenate(groups[dtype])
            buffer.flags.writeable = False
            buffers.append(buffer)
        self._buffers, self._others = tuple(buffers), tuple(others)
        self._layout = (names, tree, dtypes, tuple(spec))
        self._index, self._values = None, {}

    @classmethod
    def _unflatten(cls, layout, children):
        self = object.__new__(cls)
        count = len(layout[2])
        self._buffers, self._others = tuple(children[:count]), tuple(children[count:])
        self._layout, self._index, self._values = layout, None, {}
        return self

    def _flatten(self):
        return (*self._buffers, *self._others), self._layout

    def __reduce__(self):
        return PreparedData._unflatten, (self._layout, (*self._buffers, *self._others))

    def __deepcopy__(self, memo):
        import copy
        buffers = copy.deepcopy(self._buffers, memo)
        for buffer in buffers:
            if isinstance(buffer, np.ndarray):
                buffer.flags.writeable = False
        return PreparedData._unflatten(self._layout, (*buffers, *copy.deepcopy(self._others, memo)))

    def _read(self, entry):
        if isinstance(entry, int):
            return self._others[entry]
        dtype, offset, shape, scalar, python = entry
        buffer = self._buffers[self._layout[2].index(dtype)]
        size = int(np.prod(shape, dtype=np.int64))
        if isinstance(buffer, np.ndarray):
            if scalar:
                return buffer[offset] if python is None else python(buffer[offset])
            return buffer[offset:offset + size].reshape(shape)
        value = jax.lax.slice_in_dim(buffer, offset, offset + size).reshape(shape)
        if len(shape) < 2:
            return value
        from jax.experimental.layout import Layout, with_layout_constraint
        return with_layout_constraint(value, Layout(major_to_minor=tuple(range(len(shape)))))

    def __getitem__(self, name):
        if name in self._values:
            return self._values[name]
        _, tree, _, spec = self._layout
        if self._index is None:
            self._index = jax.tree_util.tree_unflatten(tree, range(len(spec)))
        value = jax.tree_util.tree_map(lambda leaf: self._read(spec[leaf]), self._index[name])
        # A tracer belongs to the trace that made it, which may be one branch
        # or loop body of the caller's, so only a value without one is kept.
        # Each read builds its own name alone: `**prepared` reads every name.
        if not any(isinstance(leaf, jax.core.Tracer) for leaf in jax.tree_util.tree_leaves(value)):
            self._values[name] = value
        return value

    def __iter__(self):
        return iter(self._layout[0])

    def __len__(self):
        return len(self._layout[0])

    def __contains__(self, name):
        return name in self._layout[0]

    def __repr__(self):
        return "PreparedData(" + ", ".join(self._layout[0]) + ")"


def _rk_pack_number(value: Any, dtype: Any) -> Any:
    # The Python number `value` as a NumPy scalar of `dtype` (the dtype
    # `PREPARED` declares for it), or None when no dtype is declared or the
    # dtype cannot hold it: a float rounds to a narrower float, but an integer
    # must survive exactly and a finite float may not overflow.
    if dtype is None:
        return None
    try:
        with np.errstate(all="ignore"):
            packed = np.asarray(value, dtype=dtype)[()]
    except (TypeError, ValueError, OverflowError):
        return None
    if packed.dtype.kind not in "biufc":
        return None
    if isinstance(value, float) and packed.dtype.kind in "fc":
        return packed if np.isfinite(packed) or not np.isfinite(value) else None
    return packed if packed.item() == value else None


jax.tree_util.register_pytree_node(PreparedData, PreparedData._flatten, PreparedData._unflatten)
