# Statistics reductions in plates and device procedures.
module ReactiveKernelsStatisticsExt

using Statistics: Statistics
using ReactiveKernels: ProceduresDevice
import ReactiveKernels: _plate_counted_fold

_plate_counted_fold(::typeof(Statistics.mean)) = true

# In the device form of a method, with storage from the item's own.
@inline Statistics.median(a::Union{ProceduresDevice.DeviceVector{T},ProceduresDevice.DeviceArray{T,2}}; dims = :) where {T<:Real} =
    dims === (:) ? ProceduresDevice._median(a) : invoke(Statistics.median, Tuple{AbstractArray}, a; dims)
@inline Statistics.quantile(a::ProceduresDevice.DeviceVector{<:Real}, p::Union{Real,Tuple{Vararg{Real}},AbstractVector{<:Real}};
                            sorted::Bool = false, alpha::Real = 1.0, beta::Real = alpha) =
    ProceduresDevice._quantile(a, p, alpha, beta, sorted)

end
