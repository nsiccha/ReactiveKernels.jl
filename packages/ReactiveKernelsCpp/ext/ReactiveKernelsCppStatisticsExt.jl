# Statistics' `median` and `quantile` in C++.
module ReactiveKernelsCppStatisticsExt

using ReactiveKernels, ReactiveKernelsCpp
import Statistics

ReactiveKernelsCpp._cpp_external_call(ctx, ::typeof(Statistics.median), args) =
    length(args) == 1 ? ReactiveKernelsCpp._cpp_median(ctx, only(args)) : nothing
ReactiveKernelsCpp._cpp_external_call(ctx, ::typeof(Statistics.quantile), args) =
    length(args) == 2 ? ReactiveKernelsCpp._cpp_quantile(ctx, args...) : nothing

end
