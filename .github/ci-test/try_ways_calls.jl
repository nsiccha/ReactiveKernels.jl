sum(x.v * q[1] for x in OWN)
sum(x.v * q[1] for x in OWN if x.v > 1)
sum([x.v * q[1] for x in OWN])
sum(x.v * y for x in OWN for y in q)
sum(x.v * y for x in OWN, y in q)
sum([x.v * y for x in OWN, y in q])
sum(x.v * y for (x, y) in zip(OWN, q))
sum(i * x.v * q[1] for (i, x) in enumerate(OWN))
sum(map(x -> x.v * q[1], OWN))
sum(map((x, y) -> x.v * y, OWN, q))
sum(map(value, OWN, q))
sum(x -> x.v * q[1], OWN)
maximum(x -> x.v * q[1], OWN)
maximum(x.v * q[1] for x in OWN)
prod(x.v * q[1] for x in OWN)
count(x -> x.v > 1, OWN) * q[1]
any(x -> x.v > 1, OWN) ? q[1] : q[2]
all(x.v > 1 for x in OWN) ? q[1] : q[2]
count(x.v > 1 for x in OWN) * q[1]
sum(half, x^2 for x in q)
sum(half, x * y for x in q for y in q)
sum(half(x) for x in q)
sum(half(x) for x in q if x > 3)
sum(map(half, q))
sum([half(x) for x in q])
sum(x -> half(x), q)
sum(half, q)
maximum(half, q)
sum(half.(q))
sum(map(half, (q[1], q[2])))
sum(map(half, (2.0, 4.0))) * q[1]
sum(map(half, D)) * q[1]
sum(half, D) * q[1]
sum(ntuple(half, 2)) * q[1]
sum(ntuple(k -> half(k) * q[1], 2))
sum(half, (q[1], q[2]))
sum(Iterators.map(half, q))
# sum(half, zip(q, q) isa Tuple ? q : q)
let t = 0.0; for x in OWN; t += x.v * q[1]; end; t; end
let t = 0.0; for (i, x) in enumerate(OWN); t += i * x.v * q[1]; end; t; end
let t = 0.0; for (x, y) in zip(OWN, q); t += x.v * y; end; t; end
sum(x.v * q[1] for x in skipmissing(OWN))
let t = 0.0; for x in skipmissing(OWN); t += x.v * q[1]; end; t; end
sum(i * x.v * q[1] for (i, x) in enumerate(skipmissing(OWN)))
sum(map(half, Iterators.take(q, 2)))
sum(half(x) for x in Iterators.drop(q, 1))
sum(half, skipmissing(q))
sum(broadcast(x -> half(x), q))
sum(half.(q) .* q)
minimum(half, q)
prod(half, q)
mapreduce(half, +, q)
sum(collect(half(x) for x in q))
sum(reduce(vcat, [half(x) .* q for x in q]))
mean(half, q)
mean(half, D) * q[1]
sum(sort(q; by = half) .* D)
sum(sort(D; by = half, rev = true) .* q)
sum(clamp.(half.(q), 0.0, 3.0))
sum(half.(D) .* q[1])
sum((x -> half(x)).(q))
sum((x -> x.v * q[1]).(OWN))
sum(value.(OWN, q))
sum(value.(OWN, q[1]))
sum(value.(OWN, Ref(q[1])))
sum(broadcast(half, q))
sum(half.(sum.(eachcol(q * q'))))
sum(c -> half(c[1]), eachcol(q * q'))
sum(half, reverse(q))
sum(half.(first(q, 1)))
let v = copy(q); v .= half.(q); sum(v .* D); end
let v = copy(q); v .+= half.(D); sum(v .* D); end
let v = copy(q); v .= half.(v) .* v[1]; sum(v .* D); end
