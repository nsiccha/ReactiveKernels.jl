# data: y1 y2 x
# Joint responses over explicitly declared scale and LKJCholesky priors.
begin
    a1 ~ Normal(0, 1)
    b1 ~ Normal(0, 1)
    a2 ~ Normal(0, 1)
    b2 ~ Normal(0, 1)
    mu1 = a1 .+ b1 .* x
    mu2 = a2 .+ b2 .* x
    L_scales[1:2] .~ Exponential.(1.0)
    L_L_corr ~ LKJCholesky(2, 2.0)
    L = L_scales .* L_L_corr
    eachrow(hcat(y1, y2)) .~ MvNormalCholesky.(eachrow(hcat(mu1, mu2)), Ref(L))
end
