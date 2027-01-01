module ReactiveKernelsWGSLSparseArraysExt

import SparseArrays
using ReactiveKernelsWGSL: @on_gpu, METHODS, PAIR_METHODS, ProceduresDevice

# With SparseArrays loaded, vcat asks whether any array is sparse. The arrays of
# an item and those that all items share store every entry. Julia can leave a
# recursive call to issparse when it does not fold `parent(a) === a` to true.
@on_gpu SparseArrays.issparse(::ProceduresDevice.DeviceArray) = false

end
