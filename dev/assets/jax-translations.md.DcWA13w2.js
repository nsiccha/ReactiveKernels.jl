import{Ct as e,Mt as t,at as i,it as r,n,ot as a,st as o,tt as s,yt as c}from"./chunks/framework.CqZJrKtj.js";var l=JSON.parse(`{"title":"JAX translations","description":"","frontmatter":{},"headers":[],"relativePath":"jax-translations.md","filePath":"jax-translations.md","lastUpdated":0}`),u={name:`jax-translations.md`},d={class:`jldocstring custom-block`,open:``},f=n(u,[[`render`,function(n,l,u,f,p,m){let h=e(`Badge`);return c(),r(`div`,null,[l[4]||=i(`<h1 id="JAX-translations" tabindex="-1">JAX translations <a class="header-anchor" href="#JAX-translations" aria-label="Permalink to “JAX translations”">​</a></h1><p>Companion to <a href="./jax">JAX source</a>: statistics reductions and package mappings; Base operations in helpers are in <a href="./base-operations">Base operations</a> and <a href="./jax-base-operations">Base operations in JAX helpers</a>. The Julia that <code>prepare_data</code> runs is in <a href="./jax-host">JAX host preparation</a>.</p><h2 id="Factorizations-and-triangular-solves" tabindex="-1">Factorizations and triangular solves <a class="header-anchor" href="#Factorizations-and-triangular-solves" aria-label="Permalink to “Factorizations and triangular solves”">​</a></h2><p>For a dense <code>Float32</code> or <code>Float64</code> matrix <code>A</code>, use <code>F = qr(A)</code>, <code>R = F.R</code> and <code>Q = Matrix(F.Q)</code>. Machine integers promote to floating point as in Julia. The two projections share one unpivoted QR factorization. For an <code>m × n</code> matrix, <code>Q</code> has <code>min(m, n)</code> orthonormal columns and <code>Q * R</code> reconstructs <code>A</code>. On a tall matrix the explicit <code>Matrix</code> conversion selects thin Q from Julia&#39;s implicit square operator. QR signs follow the numerical library. For a full-column-rank matrix, make the diagonal of R positive by multiplying each column of Q and the corresponding row of R by the sign of that diagonal entry. JAX can differentiate both factors on tall, full-column-rank inputs. On Julia 1.10.12, Enzyme 0.13.221 fails to differentiate the native signed factor sum in <code>LinearAlgebra.getproperty</code>. A device cell with a padded matrix of variable size cannot yet export its QR.</p><p><code>rk_cholesky_lower(A)</code> reads only the lower triangle, including when unused upper entries are nonfinite. It checks for square input and positive pivots, with runtime checks masked by the enclosing branch or plate. Empty factors and padded leading square blocks are supported. <code>diag(L)</code> reads the diagonal. Data-only factorizations and solves run in <code>prepare_data</code>. Arithmetic follows the module&#39;s <code>float_type</code>.</p><p><a href="./dense-linear-algebra">Factorizations that report failure</a> return a Boolean instead of running a check.</p><p>Use <code>LowerTriangular(A) \\ b</code> or <code>UpperTriangular(A) \\ b</code> with a square matrix and a vector or matrix right-hand side. Only the selected triangle contributes. For its inverse, solve against an <a href="/ReactiveKernels.jl/dev/dense-linear-algebra#Identity-matrices">identity matrix</a>. <code>norm(v)</code> computes a real vector&#39;s Euclidean norm with scaling for large and small magnitudes.</p><h2 id="Symmetric-eigendecomposition" tabindex="-1">Symmetric eigendecomposition <a class="header-anchor" href="#Symmetric-eigendecomposition" aria-label="Permalink to “Symmetric eigendecomposition”">​</a></h2><p><code>F = eigen(Symmetric(A))</code> exports one symmetric eigendecomposition of a dense real matrix. <code>F.values</code> contains ascending eigenvalues and the columns of <code>F.vectors</code> are orthonormal. Use <code>eigvals(Symmetric(A))</code> for eigenvalues alone. The default and <code>:U</code> use the upper triangle, and <code>:L</code> uses the lower triangle. When comparing Julia and JAX, compare reconstructed matrices or eigenspace projectors because signs and bases within repeated eigenspaces can differ. <a href="/ReactiveKernels.jl/dev/dense-linear-algebra#Factors-with-stated-signs"><code>rk_try_symmetric_eigen(A)</code></a> fixes the signs. <code>F = svd(A)</code> is translated too, read as <code>F.U</code>, <code>F.S</code> and <code>F.Vt</code>. The RK-owned <code>rk_symmetric_eigvals</code> and <code>rk_symmetric_eigvecs</code> use the upper triangle and retain their authored derivative rules. Their slope belongs to the upper triangle too, as that of <code>eigen(Symmetric(A))</code> does: an entry above the diagonal counts for both places it stands for, and the entries below it get zero (ReactiveKernels 0.2.381 and later). A dynamically padded matrix cannot be passed to the eigensolver because the padding would contribute additional eigenvalues.</p><h2 id="Index-of-a-vector-maximum" tabindex="-1">Index of a vector maximum <a class="header-anchor" href="#Index-of-a-vector-maximum" aria-label="Permalink to “Index of a vector maximum”">​</a></h2><p><code>grid[argmax(signal)]</code> and its relatives are in <a href="/ReactiveKernels.jl/dev/reductions-along-a-dimension#Of-a-vector">Positions and truth values</a>.</p><h2 id="Integer-shifts" tabindex="-1">Integer shifts <a class="header-anchor" href="#Integer-shifts" aria-label="Permalink to “Integer shifts”">​</a></h2><p><code>x &lt;&lt; n</code>, <code>x &gt;&gt; n</code>, <code>x &gt;&gt;&gt; n</code> and their broadcasts follow Julia, as in <code>cpp_source</code> (RK 0.1.590): a count at or beyond the width gives 0 (<code>&gt;&gt;</code>: the sign), and a negative count shifts the other way. On operands known while tracing the result is a Python integer, so it can size an array.</p><h2 id="Statistics-reductions" tabindex="-1">Statistics reductions <a class="header-anchor" href="#Statistics-reductions" aria-label="Permalink to “Statistics reductions”">​</a></h2><p>With Statistics loaded (<code>ReactiveKernelsJAXStatisticsExt</code>), <code>mean(x)</code>, <code>mean(f, x)</code>, <code>var(x)</code> and <code>std(x)</code> translate, with the keywords <code>dims</code> (one integer known while JAX traces, or <code>:</code>), and for <code>var</code> and <code>std</code> also <code>corrected</code> (a literal <code>true</code> or <code>false</code>) and <code>mean</code>. Each is the core <code>sum</code>, <code>length</code> and <code>size</code> translation it composes, <code>sum(x) / length(x)</code> and <code>sum(abs2.(x .- m)) / (n - corrected)</code>, so a padded row or a <code>dims</code> reduction reads only its valid entries and <code>prepare_data</code> takes NumPy&#39;s spelling. Over <code>dims</code> the reduced axis keeps length one, as in Julia. An empty argument, or one entry with <code>corrected</code>, gives Julia&#39;s NaN. Before, Statistics&#39; own methods, which branch, were refused as &quot;the function <code>_mean</code> has loops or branches&quot;.</p><h2 id="Rows-read-at-a-prepared-index" tabindex="-1">Rows read at a prepared index <a class="header-anchor" href="#Rows-read-at-a-prepared-index" aria-label="Permalink to “Rows read at a prepared index”">​</a></h2><p>A row sum of gathered table rows, <code>vec(sum(A .* table[k, :]; dims=2))</code> in any spelling the plan rewrite recognizes for every target (<a href="/ReactiveKernels.jl/dev/nonallocating#Rows-read-at-an-index">rows read at an index</a>), such as BRM&#39;s grouped HSGP term, has a grouped translation when <code>k</code> is prepared data. When its groups average at least 16 rows, <code>prepare_data</code> groups the rows by the table row they read, in blocks of 16. The compiled function reads each block&#39;s table row once, multiplies it with the block&#39;s rows of <code>A</code> and returns the sums in row order. Its reverse adds one row of cotangents per block instead of one per row, which under <code>jax.vmap</code> over many chains replaces most of an atomic scatter-add. Smaller groups keep the literal gather, and <code>prepare_data</code> passes no extra arrays for them, so their functions compile the same program as before. Values agree with the literal product up to the order of each sum&#39;s terms; an index outside the table reads what the literal gather reads. An <code>A</code> that broadcasts against the gathered rows, and an index the functions compute, keep the literal translation.</p><h2 id="Package-translations" tabindex="-1">Package translations <a class="header-anchor" href="#Package-translations" aria-label="Permalink to “Package translations”">​</a></h2><p>Extensions map their own callables during emission. Julia execution stays unchanged. Ordinary <code>jax.grad</code> differentiates the emitted primal.</p><p>Use <code>ReactiveKernelsJAX.elementwise(::typeof(f))</code> for scalar calls and <code>f.(xs)</code>. Return a Python callable name, <code>name =&gt; source</code> defining a module-level helper, or <code>nothing</code> for fallback translation. This does <strong>not</strong> register ordinary array calls: Julia&#39;s <code>exp(A)</code> is a matrix exponential; <code>exp.(A)</code> applies scalar exponentials.</p><p>For positional calls, including array-valued helpers, define <code>translate_call(ctx::Context, ::typeof(my_function), args::Vector{Operand})</code>. Qualify these names with <code>ReactiveKernelsJAX</code> as below.</p><p>This hook specializes RK&#39;s generic method after scalar/elementwise mappings and before recorded/provider source or lowered code. Keywords bypass it.</p><p>Each argument has a Python expression <code>code</code> and Julia type <code>T</code>. Parenthesize operands. Return an <code>Operand</code> or call <code>source_call(ctx, f, args)</code> for source fallback.</p><p><code>result(f, args, expression)</code> infers the native result type and rank from the call. Implement that result and shape with runtime expressions. It carries an input extent without deriving new lengths or padding axes. For shape-preserving elementwise calls, <code>elementwise_result(f, args, expression)</code> also preserves padded axes and packed shapes.</p><p>For changed shape or ragged structure, the full constructor is <code>Operand(code, T, static, extent, limit, padded)</code>. Short constructors default <code>static=false</code>, <code>extent=&quot;&quot;</code>, <code>limit=&quot;&quot;</code>, and <code>padded=0</code>.</p><table tabindex="0"><thead><tr><th style="text-align:right;">Field</th><th style="text-align:right;">Meaning</th></tr></thead><tbody><tr><td style="text-align:right;"><code>static::Bool</code></td><td style="text-align:right;">Known as a Python value while JAX traces; it can decide Python control flow. A JAX array is not static merely because its inputs are constants.</td></tr><tr><td style="text-align:right;"><code>extent::String</code></td><td style="text-align:right;">Valid row length, packed matrix shape pair or collection of lengths or shapes. Empty without padding.</td></tr><tr><td style="text-align:right;"><code>limit::String</code></td><td style="text-align:right;">Static upper-bound expression of a data-dependent integer, for loops and allocation; empty when absent.</td></tr><tr><td style="text-align:right;"><code>padded::Int</code></td><td style="text-align:right;">Bitmask of padded axes (bit <code>k-1</code> for axis <code>k</code>), implicit for a vector; for a tuple, of its fields with a length.</td></tr></tbody></table><p>Use <code>translate_call(ctx, reshape, Operand[block, shape])</code> with a padded vector and integer pair, or pass separate dimensions. Blocks of lengths four and three can represent <code>(2,2)</code> and <code>(1,3)</code>. Use the emitter&#39;s <code>size</code>, <code>vec</code>, broadcast and reduction translations. Reading <code>code.shape</code> sees only flat column-major storage. The matrix-exponential example requires dense input.</p><h3 id="Declared-names" tabindex="-1">Declared names <a class="header-anchor" href="#Declared-names" aria-label="Permalink to “Declared names”">​</a></h3>`,28),s(`details`,d,[s(`summary`,null,[l[0]||=s(`a`,{id:`ReactiveKernelsJAX`,href:`#ReactiveKernelsJAX`},[s(`span`,{class:`jlbinding`},`ReactiveKernelsJAX`)],-1),l[1]||=a(` `,-1),o(h,{type:`info`,class:`jlObjectType jlModule`,text:`Module`})]),l[3]||=i(`<div class="language-julia" dir="ltr"><button title="Copy code" data-copied="Copied" class="copy"></button><span class="lang">julia</span><pre class="shiki shiki-themes github-light github-dark" style="--shiki-light:#24292e;--shiki-dark:#e1e4e8;--shiki-light-bg:#fff;--shiki-dark-bg:#24292e;" tabindex="0" dir="ltr"><code><span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8;">ReactiveKernelsJAX</span></span></code></pre></div><p>The JAX back end of ReactiveKernels. Load it to call <a href="/ReactiveKernels.jl/dev/api#ReactiveKernels.jax_source"><code>jax_source</code></a>, and use the names below to give a function of your own a JAX translation. Everything not listed here is private.</p><p>A translation is a method of one of these for your function <code>f</code>. <code>ctx</code> is a <code>Context</code>, and each argument an <code>Operand</code>: a Python expression <code>code</code> that stands for a value of the Julia type <code>T</code>.</p><ul><li><p><code>translate_call(ctx::Context, f, args::Vector{Operand}) -&gt; Operand</code>: a call of <code>f</code>, array-valued ones included. Return <code>source_call(ctx, f, args)</code> to translate <code>f</code>&#39;s own Julia source.</p></li><li><p><code>elementwise(f)</code>: the name of the Python function that <code>f</code> is, for scalar calls and <code>f.(xs)</code>, or <code>name =&gt; source</code> for a helper <code>source</code> defines, or <code>nothing</code>.</p></li><li><p><code>elementwise_call(ctx, f, args)</code>: the same where the answer depends on the arguments, or <code>nothing</code>.</p></li><li><p><code>translate_positional(ctx, f, args)</code>: as <code>translate_call</code>, asked before the elementwise names and for callables that are types.</p></li><li><p><code>translate_keywords(ctx, f, args, kw)</code>: a call with keywords.</p></li><li><p><code>translate_lambda_call(ctx, f, positional)</code> and <code>translate_structural_call(ctx, f, positional)</code>: a call whose untranslated arguments are read, the first where one is a function literal, or <code>nothing</code>.</p></li></ul><p>What a translation is written with:</p><ul><li><p>Calls: <code>call(ctx, f, args)</code> translates any call, <code>broadcast_call(ctx, f, args)</code> a broadcast, <code>source_call(ctx, f, args)</code> the source of <code>f</code>. For a pure helper with recorded or provided Julia source and arguments that satisfy <code>is_known</code>, <code>host_call(ctx, f, args)</code> runs the helper in Python and returns a host operand, even while JAX traces a device function.</p></li><li><p>Results: <code>result(f, args, code)</code> is <code>code</code> with the type Julia infers for the call; <code>elementwise_result(f, args, code)</code> also keeps padded axes.</p></li><li><p>Text: <code>arguments(args)</code> is the comma-separated code, <code>literal(x)</code> a number as an operand, <code>python_literal(x)</code> its text, <code>atom(code)</code> and <code>infix(op, codes)</code> add the parentheses that are needed, <code>dtype(T)</code> and <code>dtype_name(T)</code> name a dtype.</p></li><li><p>Statements: <code>bind!(ctx, hint, v)</code> binds a value to a Python local, <code>emit!(ctx, line)</code> writes a line, <code>fresh(ctx, hint)</code> is an unused name, <code>helper!(ctx, name, source)</code> defines a function of the module once and returns its name, and <code>host_helper!</code> its NumPy twin.</p></li><li><p>Questions: <code>is_array(T)</code>, <code>is_scalar(T)</code>, <code>is_ragged(T)</code>, <code>is_colon(v)</code>, <code>is_known(ctx, v)</code> (its value decides Python control flow), <code>element_type(T)</code>, <code>return_type(f, types)</code>, <code>function_of(v)</code>, <code>static_symbol(ctx, v)</code>.</p></li><li><p>Tuples, types and rows: <code>tuple_element(ctx, x, i)</code>, <code>record_value(values, T)</code>, <code>type_value(T)</code>, <code>row_lengths(v)</code>, <code>length_pair(extent)</code>, <code>row_array(ctx, v)</code>.</p></li><li><p><code>refuse(message...)</code> stops with a <code>JAXEmissionError</code>; <code>location(ctx)</code> says in which recipe. <code>with_float_type(f, T)</code> runs <code>f</code> with the module&#39;s float type.</p></li></ul>`,6),o(h,{type:`info`,class:`source-link`,text:`source`},{default:t(()=>[...l[2]||=[s(`a`,{href:`https://github.com/nsiccha/ReactiveKernels.jl/blob/a183e3602afaa7300b84f6f7c5011dbb275cf8a6/packages/ReactiveKernelsJAX/src/ReactiveKernelsJAX.jl#L1-L51`,target:`_blank`,rel:`noreferrer`},`source`,-1)]]),_:1})]),l[5]||=i(`<h3 id="Host-preparation-and-helpers" tabindex="-1">Host preparation and helpers <a class="header-anchor" href="#Host-preparation-and-helpers" aria-label="Permalink to “Host preparation and helpers”">​</a></h3><p>With <code>import ReactiveKernelsJAX as J</code>, <code>w = J.host_call(ctx, f, args)</code> runs a pure Julia helper (recorded or provided source) in Python while JAX traces. Use it for known inputs such as dimensions, when <code>all(a -&gt; J.is_known(ctx, a), args)</code>. Return <code>w</code> on the host or <code>J.Operand(&quot;jnp.asarray(&quot; * w.code * &quot;)&quot;, w.T)</code> for a device array constant. Use <code>J.source_call</code> for dynamic inputs.</p><p>In <code>prepare_data</code> (<code>ctx.host !== nothing</code>), RK rewrites <code>jnp.*</code> to <code>np.*</code>, <code>jsp.*</code> to <code>ssp.*</code> (SciPy special functions), and <code>jax.scipy.linalg.*</code> to <code>scipy.linalg.*</code>. For static operands <code>result</code> does likewise, keeping shape/literal arithmetic usable in Python guards. Branch on <code>ctx.host</code> for different host mathematics. Remaining device constructs (<code>jax.lax</code>, <code>.at[...]</code>) keep the recipe on device or leave it untranslated, depending on the preparation boundary.</p><p>Use the <strong>returned name</strong> of <code>helper!(ctx, name, source)</code>. Each module-wide unique name emits once, with an <code>_np</code> NumPy twin on the host. For static operands on device use <code>host_helper!(ctx, name, source)</code> where possible because <code>result</code> cannot see inside Python helpers. <code>elementwise</code> pairs select automatically. Keep inputs read-only. RK cannot enforce Python ownership or translate independently written derivatives.</p><h3 id="Executable-scalar-and-matrix-example" tabindex="-1">Executable scalar and matrix example <a class="header-anchor" href="#Executable-scalar-and-matrix-example" aria-label="Permalink to “Executable scalar and matrix example”">​</a></h3><p>This file defines owned helpers, mappings and kernels. The loop in <code>triple</code> requires its mapping for translation; matrix exponential demonstrates whole-array mathematics distinct from elementwise mapping.</p><div class="vp-raw-html"><div class="markdown"><pre><code class="language-julia">module JAXTranslationExample

using ReactiveKernels
using LinearAlgebra
import ReactiveKernelsJAX as J

# A package owns these Julia functions; its extension for ReactiveKernelsJAX owns
# the mappings.
function triple&#40;x&#41;
    result &#61; zero&#40;x&#41;
    for _ in 1:3
        result &#43;&#61; x
    end
    result
end

J.elementwise&#40;::typeof&#40;triple&#41;&#41; &#61; &quot;_example_triple&quot; &#61;&gt; &quot;&quot;&quot;
def _example_triple&#40;x&#41;:
    return 3 * x
&quot;&quot;&quot;

# An ordinary call on an array has its own translation. Here its mathematics
# happens to be elementwise too, so preserve the input&#39;s padded axes as well.
function J.translate_call&#40;ctx::J.Context, ::typeof&#40;triple&#41;,
                          args::Vector&#123;J.Operand&#125;&#41;
    J.elementwise_result&#40;triple, args, &quot;3 * &#40;&quot; * only&#40;args&#41;.code * &quot;&#41;&quot;&#41;
end

matrix_exponential&#40;A::AbstractMatrix&#41; &#61; exp&#40;A&#41;
function J.translate_call&#40;ctx::J.Context, ::typeof&#40;matrix_exponential&#41;,
                          args::Vector&#123;J.Operand&#125;&#41;
    J.result&#40;matrix_exponential, args,
                   &quot;jax.scipy.linalg.expm&#40;&quot; * only&#40;args&#41;.code * &quot;&#41;&quot;&#41;
end

# Types supplied to jax_source select scalar, vector, or matrix inputs.
@kernel mapped&#40;x&#41; &#61; begin
    y &#61; triple&#40;x&#41;
    total &#61; sum&#40;y&#41;
    return y, total
end

# The matrix result must keep its rank for the following matrix-vector product.
@kernel mapped_product&#40;A::Matrix&#123;Float64&#125;, v::Vector&#123;Float64&#125;&#41; &#61; begin
    B &#61; triple&#40;A&#41;
    total &#61; sum&#40;B * v&#41;
    return total
end

@kernel prepared&#40;scale::Float64, x&#41; &#61; begin
    y &#61; triple&#40;x&#41;
    total &#61; scale * sum&#40;y&#41;
    return total
end

@kernel exponential&#40;scale::Float64, A::Matrix&#123;Float64&#125;&#41; &#61; begin
    E &#61; matrix_exponential&#40;A&#41;
    total &#61; scale * sum&#40;E&#41;
    return total
end

end # module
</code></pre>
</div></div><p>Emit scalar and matrix device calls, and a data-only matrix exponential in host preparation:</p><div class="language-julia" dir="ltr"><button title="Copy code" data-copied="Copied" class="copy"></button><span class="lang">julia</span><pre class="shiki shiki-themes github-light github-dark" style="--shiki-light:#24292e;--shiki-dark:#e1e4e8;--shiki-light-bg:#fff;--shiki-dark-bg:#24292e;" tabindex="0" dir="ltr"><code><span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8;">ex </span><span style="--shiki-light:#c62739;--shiki-dark:#F97583;">=</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8;"> JAXTranslationExample</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8;">scalar_source </span><span style="--shiki-light:#c62739;--shiki-dark:#F97583;">=</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF;"> jax_source</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8;">(ex</span><span style="--shiki-light:#c62739;--shiki-dark:#F97583;">.</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8;">mapped; have</span><span style="--shiki-light:#c62739;--shiki-dark:#F97583;">=</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8;">(</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF;">:x</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8;">,), want</span><span style="--shiki-light:#c62739;--shiki-dark:#F97583;">=</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF;">:total</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8;">, types</span><span style="--shiki-light:#c62739;--shiki-dark:#F97583;">=</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8;">(x</span><span style="--shiki-light:#c62739;--shiki-dark:#F97583;">=</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8;">Float64,))</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8;">matrix_source </span><span style="--shiki-light:#c62739;--shiki-dark:#F97583;">=</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF;"> jax_source</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8;">(ex</span><span style="--shiki-light:#c62739;--shiki-dark:#F97583;">.</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8;">mapped_product; have</span><span style="--shiki-light:#c62739;--shiki-dark:#F97583;">=</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8;">(</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF;">:A</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8;">, </span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF;">:v</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8;">), want</span><span style="--shiki-light:#c62739;--shiki-dark:#F97583;">=</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF;">:total</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8;">)</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8;">host_source </span><span style="--shiki-light:#c62739;--shiki-dark:#F97583;">=</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF;"> jax_source</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8;">(ex</span><span style="--shiki-light:#c62739;--shiki-dark:#F97583;">.</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8;">exponential; have</span><span style="--shiki-light:#c62739;--shiki-dark:#F97583;">=</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8;">(</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF;">:scale</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8;">, </span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF;">:A</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8;">), want</span><span style="--shiki-light:#c62739;--shiki-dark:#F97583;">=</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF;">:total</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8;">, data</span><span style="--shiki-light:#c62739;--shiki-dark:#F97583;">=</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8;">(</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF;">:A</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8;">,))</span></span>
<span class="line"><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF;">print</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8;">(host_source)</span></span></code></pre></div><div class="language-" dir="ltr"><button title="Copy code" data-copied="Copied" class="copy"></button><span class="lang"></span><pre class="shiki shiki-themes github-light github-dark" style="--shiki-light:#24292e;--shiki-dark:#e1e4e8;--shiki-light-bg:#fff;--shiki-dark-bg:#24292e;" tabindex="0" dir="ltr"><code><span class="line"><span style="--shiki-light:#24292e;--shiki-dark:#e1e4e8;">&quot;&quot;&quot;Generated by ReactiveKernels.jax_source; do not edit.&quot;&quot;&quot;</span></span>
<span class="line"><span style="--shiki-light:#24292e;--shiki-dark:#e1e4e8;">import scipy.linalg</span></span>
<span class="line"><span style="--shiki-light:#24292e;--shiki-dark:#e1e4e8;">import collections.abc</span></span>
<span class="line"><span style="--shiki-light:#24292e;--shiki-dark:#e1e4e8;">import numpy as np</span></span>
<span class="line"><span style="--shiki-light:#24292e;--shiki-dark:#e1e4e8;">import scipy.special as ssp</span></span>
<span class="line"><span style="--shiki-light:#24292e;--shiki-dark:#e1e4e8;">from typing import Any</span></span>
<span class="line"></span>
<span class="line"><span style="--shiki-light:#24292e;--shiki-dark:#e1e4e8;">import jax</span></span>
<span class="line"><span style="--shiki-light:#24292e;--shiki-dark:#e1e4e8;">import jax.numpy as jnp</span></span>
<span class="line"><span style="--shiki-light:#24292e;--shiki-dark:#e1e4e8;">import jax.scipy.linalg</span></span>
<span class="line"><span style="--shiki-light:#24292e;--shiki-dark:#e1e4e8;">import jax.scipy.special as jsp</span></span>
<span class="line"><span style="--shiki-light:#24292e;--shiki-dark:#e1e4e8;">from jax.typing import ArrayLike</span></span>
<span class="line"></span>
<span class="line"><span style="--shiki-light:#24292e;--shiki-dark:#e1e4e8;">jax.config.update(&quot;jax_enable_x64&quot;, True)</span></span>
<span class="line"></span>
<span class="line"><span style="--shiki-light:#24292e;--shiki-dark:#e1e4e8;">INPUTS = (&quot;scale&quot;, &quot;total_data1&quot;)</span></span>
<span class="line"><span style="--shiki-light:#24292e;--shiki-dark:#e1e4e8;">PREPARED = {&quot;total_data1&quot;: {&quot;dtype&quot;: &quot;float64&quot;, &quot;ndim&quot;: 0, &quot;ragged&quot;: False}}</span></span>
<span class="line"></span>
<span class="line"></span>
<span class="line"><span style="--shiki-light:#24292e;--shiki-dark:#e1e4e8;">class PreparedData(collections.abc.Mapping):</span></span>
<span class="line"><span style="--shiki-light:#24292e;--shiki-dark:#e1e4e8;">    &quot;&quot;&quot;The prepared data by name: what \`prepare_data\` and the layout functions return.</span></span>
<span class="line"></span>
<span class="line"><span style="--shiki-light:#24292e;--shiki-dark:#e1e4e8;">    It reads like a dict (\`prepared[&quot;x&quot;]\`, \`.get\`, \`.items()\`, \`f(u, **prepared)\`)</span></span>
<span class="line"><span style="--shiki-light:#24292e;--shiki-dark:#e1e4e8;">    and \`dict(prepared)\` gives a plain dict of the same values. It cannot be</span></span>
<span class="line"><span style="--shiki-light:#24292e;--shiki-dark:#e1e4e8;">    changed in place: build a new one with \`PreparedData({**prepared, name: value})\`.</span></span>
<span class="line"></span>
<span class="line"><span style="--shiki-light:#24292e;--shiki-dark:#e1e4e8;">    As a JAX pytree its leaves are one flat array per dtype, which hold every</span></span>
<span class="line"><span style="--shiki-light:#24292e;--shiki-dark:#e1e4e8;">    NumPy array and scalar, followed by any other value as its own leaf (a JAX</span></span>
<span class="line"><span style="--shiki-light:#24292e;--shiki-dark:#e1e4e8;">    array keeps its device). A static value (an integer that sets a shape, a</span></span>
<span class="line"><span style="--shiki-light:#24292e;--shiki-dark:#e1e4e8;">    string or an array of strings) is part of its structure, not a leaf, so a</span></span>
<span class="line"><span style="--shiki-light:#24292e;--shiki-dark:#e1e4e8;">    new one traces a jitted function again. A Python number that \`PREPARED\` declares a scalar</span></span>
<span class="line"><span style="--shiki-light:#24292e;--shiki-dark:#e1e4e8;">    is held at that dtype too: reading it gives the Python number, rounded to</span></span>
<span class="line"><span style="--shiki-light:#24292e;--shiki-dark:#e1e4e8;">    the declared width, and inside a traced function it is a scalar of that</span></span>
<span class="line"><span style="--shiki-light:#24292e;--shiki-dark:#e1e4e8;">    dtype rather than a weakly typed one. A number the declared dtype cannot</span></span>
<span class="line"><span style="--shiki-light:#24292e;--shiki-dark:#e1e4e8;">    hold stays its own leaf. Passing it to a jitted function costs a few leaves</span></span>
<span class="line"><span style="--shiki-light:#24292e;--shiki-dark:#e1e4e8;">    however many arrays it holds, and the function reads each value as a static</span></span>
<span class="line"><span style="--shiki-light:#24292e;--shiki-dark:#e1e4e8;">    slice of its array. A value of two or more dimensions is read with the</span></span>
<span class="line"><span style="--shiki-light:#24292e;--shiki-dark:#e1e4e8;">    row-major layout an argument has (\`with_layout_constraint\`): unpinned, the</span></span>
<span class="line"><span style="--shiki-light:#24292e;--shiki-dark:#e1e4e8;">    reshape of a slice leaves its layout to XLA, whose choice under \`vmap\` over</span></span>
<span class="line"><span style="--shiki-light:#24292e;--shiki-dark:#e1e4e8;">    many chains slowed the computations reading it (snag</span></span>
<span class="line"><span style="--shiki-light:#24292e;--shiki-dark:#e1e4e8;">    \`packed-preparedd-20adb5a4\`). \`jax.device_put\` and \`jax.tree_util.tree_map\`</span></span>
<span class="line"><span style="--shiki-light:#24292e;--shiki-dark:#e1e4e8;">    keep it packed.</span></span>
<span class="line"><span style="--shiki-light:#24292e;--shiki-dark:#e1e4e8;">    &quot;&quot;&quot;</span></span>
<span class="line"></span>
<span class="line"><span style="--shiki-light:#24292e;--shiki-dark:#e1e4e8;">    __slots__ = (&quot;_buffers&quot;, &quot;_others&quot;, &quot;_layout&quot;, &quot;_index&quot;, &quot;_values&quot;)</span></span>
<span class="line"></span>
<span class="line"><span style="--shiki-light:#24292e;--shiki-dark:#e1e4e8;">    def __init__(self, values=(), scalars=None, /, **named):</span></span>
<span class="line"><span style="--shiki-light:#24292e;--shiki-dark:#e1e4e8;">        values = dict(values, **named)</span></span>
<span class="line"><span style="--shiki-light:#24292e;--shiki-dark:#e1e4e8;">        names = tuple(values)</span></span>
<span class="line"><span style="--shiki-light:#24292e;--shiki-dark:#e1e4e8;">        if scalars is None:</span></span>
<span class="line"><span style="--shiki-light:#24292e;--shiki-dark:#e1e4e8;">            scalars = globals().get(&quot;_RK_PREPARED_SCALARS&quot;, {})</span></span>
<span class="line"><span style="--shiki-light:#24292e;--shiki-dark:#e1e4e8;">        pairs, tree = jax.tree_util.tree_flatten_with_path(values)</span></span>
<span class="line"><span style="--shiki-light:#24292e;--shiki-dark:#e1e4e8;">        groups, spec, others = {}, [], []</span></span>
<span class="line"><span style="--shiki-light:#24292e;--shiki-dark:#e1e4e8;">        for path, leaf in pairs:</span></span>
<span class="line"><span style="--shiki-light:#24292e;--shiki-dark:#e1e4e8;">            python = None</span></span>
<span class="line"><span style="--shiki-light:#24292e;--shiki-dark:#e1e4e8;">            if type(leaf) in (bool, int, float, complex) and len(path) == 1:</span></span>
<span class="line"><span style="--shiki-light:#24292e;--shiki-dark:#e1e4e8;">                packed = _rk_pack_number(leaf, scalars.get(getattr(path[0], &quot;key&quot;, None)))</span></span>
<span class="line"><span style="--shiki-light:#24292e;--shiki-dark:#e1e4e8;">                if packed is not None:</span></span>
<span class="line"><span style="--shiki-light:#24292e;--shiki-dark:#e1e4e8;">                    leaf, python = packed, type(leaf)</span></span>
<span class="line"><span style="--shiki-light:#24292e;--shiki-dark:#e1e4e8;">            if isinstance(leaf, (np.ndarray, np.generic)) and leaf.dtype.kind in &quot;biufc&quot;:</span></span>
<span class="line"><span style="--shiki-light:#24292e;--shiki-dark:#e1e4e8;">                array = np.asarray(leaf)</span></span>
<span class="line"><span style="--shiki-light:#24292e;--shiki-dark:#e1e4e8;">                group = groups.setdefault(array.dtype, [])</span></span>
<span class="line"><span style="--shiki-light:#24292e;--shiki-dark:#e1e4e8;">                offset = sum(part.size for part in group)</span></span>
<span class="line"><span style="--shiki-light:#24292e;--shiki-dark:#e1e4e8;">                group.append(array.reshape(-1))</span></span>
<span class="line"><span style="--shiki-light:#24292e;--shiki-dark:#e1e4e8;">                spec.append((array.dtype, offset, array.shape, isinstance(leaf, np.generic), python))</span></span>
<span class="line"><span style="--shiki-light:#24292e;--shiki-dark:#e1e4e8;">            else:</span></span>
<span class="line"><span style="--shiki-light:#24292e;--shiki-dark:#e1e4e8;">                spec.append(len(others))</span></span>
<span class="line"><span style="--shiki-light:#24292e;--shiki-dark:#e1e4e8;">                others.append(leaf)</span></span>
<span class="line"><span style="--shiki-light:#24292e;--shiki-dark:#e1e4e8;">        dtypes = tuple(groups)</span></span>
<span class="line"><span style="--shiki-light:#24292e;--shiki-dark:#e1e4e8;">        buffers = []</span></span>
<span class="line"><span style="--shiki-light:#24292e;--shiki-dark:#e1e4e8;">        for dtype in dtypes:</span></span>
<span class="line"><span style="--shiki-light:#24292e;--shiki-dark:#e1e4e8;">            buffer = np.concatenate(groups[dtype])</span></span>
<span class="line"><span style="--shiki-light:#24292e;--shiki-dark:#e1e4e8;">            buffer.flags.writeable = False</span></span>
<span class="line"><span style="--shiki-light:#24292e;--shiki-dark:#e1e4e8;">            buffers.append(buffer)</span></span>
<span class="line"><span style="--shiki-light:#24292e;--shiki-dark:#e1e4e8;">        self._buffers, self._others = tuple(buffers), tuple(others)</span></span>
<span class="line"><span style="--shiki-light:#24292e;--shiki-dark:#e1e4e8;">        self._layout = (names, tree, dtypes, tuple(spec))</span></span>
<span class="line"><span style="--shiki-light:#24292e;--shiki-dark:#e1e4e8;">        self._index, self._values = None, {}</span></span>
<span class="line"></span>
<span class="line"><span style="--shiki-light:#24292e;--shiki-dark:#e1e4e8;">    @classmethod</span></span>
<span class="line"><span style="--shiki-light:#24292e;--shiki-dark:#e1e4e8;">    def _unflatten(cls, layout, children):</span></span>
<span class="line"><span style="--shiki-light:#24292e;--shiki-dark:#e1e4e8;">        self = object.__new__(cls)</span></span>
<span class="line"><span style="--shiki-light:#24292e;--shiki-dark:#e1e4e8;">        count = len(layout[2])</span></span>
<span class="line"><span style="--shiki-light:#24292e;--shiki-dark:#e1e4e8;">        self._buffers, self._others = tuple(children[:count]), tuple(children[count:])</span></span>
<span class="line"><span style="--shiki-light:#24292e;--shiki-dark:#e1e4e8;">        self._layout, self._index, self._values = layout, None, {}</span></span>
<span class="line"><span style="--shiki-light:#24292e;--shiki-dark:#e1e4e8;">        return self</span></span>
<span class="line"></span>
<span class="line"><span style="--shiki-light:#24292e;--shiki-dark:#e1e4e8;">    def _flatten(self):</span></span>
<span class="line"><span style="--shiki-light:#24292e;--shiki-dark:#e1e4e8;">        return (*self._buffers, *self._others), self._layout</span></span>
<span class="line"></span>
<span class="line"><span style="--shiki-light:#24292e;--shiki-dark:#e1e4e8;">    def __reduce__(self):</span></span>
<span class="line"><span style="--shiki-light:#24292e;--shiki-dark:#e1e4e8;">        return PreparedData._unflatten, (self._layout, (*self._buffers, *self._others))</span></span>
<span class="line"></span>
<span class="line"><span style="--shiki-light:#24292e;--shiki-dark:#e1e4e8;">    def __deepcopy__(self, memo):</span></span>
<span class="line"><span style="--shiki-light:#24292e;--shiki-dark:#e1e4e8;">        import copy</span></span>
<span class="line"><span style="--shiki-light:#24292e;--shiki-dark:#e1e4e8;">        buffers = copy.deepcopy(self._buffers, memo)</span></span>
<span class="line"><span style="--shiki-light:#24292e;--shiki-dark:#e1e4e8;">        for buffer in buffers:</span></span>
<span class="line"><span style="--shiki-light:#24292e;--shiki-dark:#e1e4e8;">            if isinstance(buffer, np.ndarray):</span></span>
<span class="line"><span style="--shiki-light:#24292e;--shiki-dark:#e1e4e8;">                buffer.flags.writeable = False</span></span>
<span class="line"><span style="--shiki-light:#24292e;--shiki-dark:#e1e4e8;">        return PreparedData._unflatten(self._layout, (*buffers, *copy.deepcopy(self._others, memo)))</span></span>
<span class="line"></span>
<span class="line"><span style="--shiki-light:#24292e;--shiki-dark:#e1e4e8;">    def _read(self, entry):</span></span>
<span class="line"><span style="--shiki-light:#24292e;--shiki-dark:#e1e4e8;">        if isinstance(entry, int):</span></span>
<span class="line"><span style="--shiki-light:#24292e;--shiki-dark:#e1e4e8;">            return self._others[entry]</span></span>
<span class="line"><span style="--shiki-light:#24292e;--shiki-dark:#e1e4e8;">        dtype, offset, shape, scalar, python = entry</span></span>
<span class="line"><span style="--shiki-light:#24292e;--shiki-dark:#e1e4e8;">        buffer = self._buffers[self._layout[2].index(dtype)]</span></span>
<span class="line"><span style="--shiki-light:#24292e;--shiki-dark:#e1e4e8;">        size = int(np.prod(shape, dtype=np.int64))</span></span>
<span class="line"><span style="--shiki-light:#24292e;--shiki-dark:#e1e4e8;">        if isinstance(buffer, np.ndarray):</span></span>
<span class="line"><span style="--shiki-light:#24292e;--shiki-dark:#e1e4e8;">            if scalar:</span></span>
<span class="line"><span style="--shiki-light:#24292e;--shiki-dark:#e1e4e8;">                return buffer[offset] if python is None else python(buffer[offset])</span></span>
<span class="line"><span style="--shiki-light:#24292e;--shiki-dark:#e1e4e8;">            return buffer[offset:offset + size].reshape(shape)</span></span>
<span class="line"><span style="--shiki-light:#24292e;--shiki-dark:#e1e4e8;">        value = jax.lax.slice_in_dim(buffer, offset, offset + size).reshape(shape)</span></span>
<span class="line"><span style="--shiki-light:#24292e;--shiki-dark:#e1e4e8;">        if len(shape) &lt; 2:</span></span>
<span class="line"><span style="--shiki-light:#24292e;--shiki-dark:#e1e4e8;">            return value</span></span>
<span class="line"><span style="--shiki-light:#24292e;--shiki-dark:#e1e4e8;">        from jax.experimental.layout import Layout, with_layout_constraint</span></span>
<span class="line"><span style="--shiki-light:#24292e;--shiki-dark:#e1e4e8;">        return with_layout_constraint(value, Layout(major_to_minor=tuple(range(len(shape)))))</span></span>
<span class="line"></span>
<span class="line"><span style="--shiki-light:#24292e;--shiki-dark:#e1e4e8;">    def __getitem__(self, name):</span></span>
<span class="line"><span style="--shiki-light:#24292e;--shiki-dark:#e1e4e8;">        if name in self._values:</span></span>
<span class="line"><span style="--shiki-light:#24292e;--shiki-dark:#e1e4e8;">            return self._values[name]</span></span>
<span class="line"><span style="--shiki-light:#24292e;--shiki-dark:#e1e4e8;">        _, tree, _, spec = self._layout</span></span>
<span class="line"><span style="--shiki-light:#24292e;--shiki-dark:#e1e4e8;">        if self._index is None:</span></span>
<span class="line"><span style="--shiki-light:#24292e;--shiki-dark:#e1e4e8;">            self._index = jax.tree_util.tree_unflatten(tree, range(len(spec)))</span></span>
<span class="line"><span style="--shiki-light:#24292e;--shiki-dark:#e1e4e8;">        value = jax.tree_util.tree_map(lambda leaf: self._read(spec[leaf]), self._index[name])</span></span>
<span class="line"><span style="--shiki-light:#24292e;--shiki-dark:#e1e4e8;">        # A tracer belongs to the trace that made it, which may be one branch</span></span>
<span class="line"><span style="--shiki-light:#24292e;--shiki-dark:#e1e4e8;">        # or loop body of the caller&#39;s, so only a value without one is kept.</span></span>
<span class="line"><span style="--shiki-light:#24292e;--shiki-dark:#e1e4e8;">        # Each read builds its own name alone: \`**prepared\` reads every name.</span></span>
<span class="line"><span style="--shiki-light:#24292e;--shiki-dark:#e1e4e8;">        if not any(isinstance(leaf, jax.core.Tracer) for leaf in jax.tree_util.tree_leaves(value)):</span></span>
<span class="line"><span style="--shiki-light:#24292e;--shiki-dark:#e1e4e8;">            self._values[name] = value</span></span>
<span class="line"><span style="--shiki-light:#24292e;--shiki-dark:#e1e4e8;">        return value</span></span>
<span class="line"></span>
<span class="line"><span style="--shiki-light:#24292e;--shiki-dark:#e1e4e8;">    def __iter__(self):</span></span>
<span class="line"><span style="--shiki-light:#24292e;--shiki-dark:#e1e4e8;">        return iter(self._layout[0])</span></span>
<span class="line"></span>
<span class="line"><span style="--shiki-light:#24292e;--shiki-dark:#e1e4e8;">    def __len__(self):</span></span>
<span class="line"><span style="--shiki-light:#24292e;--shiki-dark:#e1e4e8;">        return len(self._layout[0])</span></span>
<span class="line"></span>
<span class="line"><span style="--shiki-light:#24292e;--shiki-dark:#e1e4e8;">    def __contains__(self, name):</span></span>
<span class="line"><span style="--shiki-light:#24292e;--shiki-dark:#e1e4e8;">        return name in self._layout[0]</span></span>
<span class="line"></span>
<span class="line"><span style="--shiki-light:#24292e;--shiki-dark:#e1e4e8;">    def __repr__(self):</span></span>
<span class="line"><span style="--shiki-light:#24292e;--shiki-dark:#e1e4e8;">        return &quot;PreparedData(&quot; + &quot;, &quot;.join(self._layout[0]) + &quot;)&quot;</span></span>
<span class="line"></span>
<span class="line"></span>
<span class="line"><span style="--shiki-light:#24292e;--shiki-dark:#e1e4e8;">def _rk_pack_number(value: Any, dtype: Any) -&gt; Any:</span></span>
<span class="line"><span style="--shiki-light:#24292e;--shiki-dark:#e1e4e8;">    # The Python number \`value\` as a NumPy scalar of \`dtype\` (the dtype</span></span>
<span class="line"><span style="--shiki-light:#24292e;--shiki-dark:#e1e4e8;">    # \`PREPARED\` declares for it), or None when no dtype is declared or the</span></span>
<span class="line"><span style="--shiki-light:#24292e;--shiki-dark:#e1e4e8;">    # dtype cannot hold it: a float rounds to a narrower float, but an integer</span></span>
<span class="line"><span style="--shiki-light:#24292e;--shiki-dark:#e1e4e8;">    # must survive exactly and a finite float may not overflow.</span></span>
<span class="line"><span style="--shiki-light:#24292e;--shiki-dark:#e1e4e8;">    if dtype is None:</span></span>
<span class="line"><span style="--shiki-light:#24292e;--shiki-dark:#e1e4e8;">        return None</span></span>
<span class="line"><span style="--shiki-light:#24292e;--shiki-dark:#e1e4e8;">    try:</span></span>
<span class="line"><span style="--shiki-light:#24292e;--shiki-dark:#e1e4e8;">        with np.errstate(all=&quot;ignore&quot;):</span></span>
<span class="line"><span style="--shiki-light:#24292e;--shiki-dark:#e1e4e8;">            packed = np.asarray(value, dtype=dtype)[()]</span></span>
<span class="line"><span style="--shiki-light:#24292e;--shiki-dark:#e1e4e8;">    except (TypeError, ValueError, OverflowError):</span></span>
<span class="line"><span style="--shiki-light:#24292e;--shiki-dark:#e1e4e8;">        return None</span></span>
<span class="line"><span style="--shiki-light:#24292e;--shiki-dark:#e1e4e8;">    if packed.dtype.kind not in &quot;biufc&quot;:</span></span>
<span class="line"><span style="--shiki-light:#24292e;--shiki-dark:#e1e4e8;">        return None</span></span>
<span class="line"><span style="--shiki-light:#24292e;--shiki-dark:#e1e4e8;">    if isinstance(value, float) and packed.dtype.kind in &quot;fc&quot;:</span></span>
<span class="line"><span style="--shiki-light:#24292e;--shiki-dark:#e1e4e8;">        return packed if np.isfinite(packed) or not np.isfinite(value) else None</span></span>
<span class="line"><span style="--shiki-light:#24292e;--shiki-dark:#e1e4e8;">    return packed if packed.item() == value else None</span></span>
<span class="line"></span>
<span class="line"></span>
<span class="line"><span style="--shiki-light:#24292e;--shiki-dark:#e1e4e8;">jax.tree_util.register_pytree_node(PreparedData, PreparedData._flatten, PreparedData._unflatten)</span></span>
<span class="line"></span>
<span class="line"></span>
<span class="line"><span style="--shiki-light:#24292e;--shiki-dark:#e1e4e8;">_RK_PREPARED_SCALARS = {&quot;total_data1&quot;: &quot;float64&quot;}</span></span>
<span class="line"></span>
<span class="line"></span>
<span class="line"><span style="--shiki-light:#24292e;--shiki-dark:#e1e4e8;">def prepare_data(A: ArrayLike) -&gt; PreparedData:</span></span>
<span class="line"><span style="--shiki-light:#24292e;--shiki-dark:#e1e4e8;">    &quot;&quot;&quot;The functions&#39; data inputs, computed from the raw data once per dataset.</span></span>
<span class="line"></span>
<span class="line"><span style="--shiki-light:#24292e;--shiki-dark:#e1e4e8;">    Pass the data by the names the model reads them; a list of arrays is a ragged</span></span>
<span class="line"><span style="--shiki-light:#24292e;--shiki-dark:#e1e4e8;">    column. Call the other functions with the result: \`f(u, **prepared)\`.</span></span>
<span class="line"><span style="--shiki-light:#24292e;--shiki-dark:#e1e4e8;">    &quot;&quot;&quot;</span></span>
<span class="line"><span style="--shiki-light:#24292e;--shiki-dark:#e1e4e8;">    A = np.asarray(A, dtype=np.float64)</span></span>
<span class="line"><span style="--shiki-light:#24292e;--shiki-dark:#e1e4e8;">    if A.ndim != 2: raise ValueError(&quot;authored argument requires Matrix{Float64}&quot;)</span></span>
<span class="line"><span style="--shiki-light:#24292e;--shiki-dark:#e1e4e8;">    E = scipy.linalg.expm(A)</span></span>
<span class="line"><span style="--shiki-light:#24292e;--shiki-dark:#e1e4e8;">    total_data1 = np.sum(E)</span></span>
<span class="line"><span style="--shiki-light:#24292e;--shiki-dark:#e1e4e8;">    return PreparedData({&quot;total_data1&quot;: total_data1})</span></span>
<span class="line"></span>
<span class="line"></span>
<span class="line"><span style="--shiki-light:#24292e;--shiki-dark:#e1e4e8;">def kernel(scale: ArrayLike, **prepared: ArrayLike) -&gt; jax.Array:</span></span>
<span class="line"><span style="--shiki-light:#24292e;--shiki-dark:#e1e4e8;">    &quot;&quot;&quot;Compute \`total\` from the inputs.&quot;&quot;&quot;</span></span>
<span class="line"><span style="--shiki-light:#24292e;--shiki-dark:#e1e4e8;">    total_data1 = prepared[&quot;total_data1&quot;]</span></span>
<span class="line"><span style="--shiki-light:#24292e;--shiki-dark:#e1e4e8;">    if not (jnp.asarray(scale).ndim == 0 and (jnp.asarray(scale).dtype == jnp.float64)):</span></span>
<span class="line"><span style="--shiki-light:#24292e;--shiki-dark:#e1e4e8;">        raise ValueError(&quot;authored argument requires Float64&quot;)</span></span>
<span class="line"><span style="--shiki-light:#24292e;--shiki-dark:#e1e4e8;">    total = scale * total_data1</span></span>
<span class="line"><span style="--shiki-light:#24292e;--shiki-dark:#e1e4e8;">    return jnp.asarray(total, dtype=jnp.float64)</span></span>
<span class="line"></span>
<span class="line"></span>
<span class="line"><span style="--shiki-light:#24292e;--shiki-dark:#e1e4e8;">def _rk_batched_gradient(density: Any, positions: ArrayLike, data: Any) -&gt; tuple:</span></span>
<span class="line"><span style="--shiki-light:#24292e;--shiki-dark:#e1e4e8;">    return jax.vmap(jax.value_and_grad(lambda p: density(p, **data)))(positions)</span></span>
<span class="line"></span>
<span class="line"></span>
<span class="line"><span style="--shiki-light:#24292e;--shiki-dark:#e1e4e8;">def bind_gradient(density: Any, prepared: Any, *, device: Any = None, memory_budget_bytes: int | None = None,</span></span>
<span class="line"><span style="--shiki-light:#24292e;--shiki-dark:#e1e4e8;">                  compiler_options: dict[str, Any] | None = None) -&gt; Any:</span></span>
<span class="line"><span style="--shiki-light:#24292e;--shiki-dark:#e1e4e8;">    &quot;&quot;&quot;Bind a batched value-and-gradient to prepared data on one device.</span></span>
<span class="line"></span>
<span class="line"><span style="--shiki-light:#24292e;--shiki-dark:#e1e4e8;">    Call the result with a floating-point array whose leading axis is chains.</span></span>
<span class="line"><span style="--shiki-light:#24292e;--shiki-dark:#e1e4e8;">    The first call at a shape and dtype runs one feasible layout. An explicit</span></span>
<span class="line"><span style="--shiki-light:#24292e;--shiki-dark:#e1e4e8;">    gradient.calibrate(positions, repeats=3) measures eligible layouts and</span></span>
<span class="line"><span style="--shiki-light:#24292e;--shiki-dark:#e1e4e8;">    installs its winner for subsequent calls on this binding. It returns the</span></span>
<span class="line"><span style="--shiki-light:#24292e;--shiki-dark:#e1e4e8;">    timing rows, winner first (empty without a layout selector). Overlapping</span></span>
<span class="line"><span style="--shiki-light:#24292e;--shiki-dark:#e1e4e8;">    pilot timings trigger 12 interleaved rounds among the close contenders.</span></span>
<span class="line"></span>
<span class="line"><span style="--shiki-light:#24292e;--shiki-dark:#e1e4e8;">    memory_budget_bytes limits the executable&#39;s planned device buffer bytes.</span></span>
<span class="line"><span style="--shiki-light:#24292e;--shiki-dark:#e1e4e8;">    The device allocator, other live arrays and backend overhead are separate.</span></span>
<span class="line"><span style="--shiki-light:#24292e;--shiki-dark:#e1e4e8;">    compiler_options is copied at binding and passed to the outer jax.jit for</span></span>
<span class="line"><span style="--shiki-light:#24292e;--shiki-dark:#e1e4e8;">    every shape and calibration candidate. None keeps JAX&#39;s defaults.</span></span>
<span class="line"><span style="--shiki-light:#24292e;--shiki-dark:#e1e4e8;">    &quot;&quot;&quot;</span></span>
<span class="line"><span style="--shiki-light:#24292e;--shiki-dark:#e1e4e8;">    from copy import deepcopy</span></span>
<span class="line"><span style="--shiki-light:#24292e;--shiki-dark:#e1e4e8;">    from functools import partial</span></span>
<span class="line"><span style="--shiki-light:#24292e;--shiki-dark:#e1e4e8;">    from operator import index</span></span>
<span class="line"><span style="--shiki-light:#24292e;--shiki-dark:#e1e4e8;">    from threading import RLock</span></span>
<span class="line"></span>
<span class="line"><span style="--shiki-light:#24292e;--shiki-dark:#e1e4e8;">    if memory_budget_bytes is not None:</span></span>
<span class="line"><span style="--shiki-light:#24292e;--shiki-dark:#e1e4e8;">        memory_budget_bytes = index(memory_budget_bytes)</span></span>
<span class="line"><span style="--shiki-light:#24292e;--shiki-dark:#e1e4e8;">        if memory_budget_bytes &lt; 0:</span></span>
<span class="line"><span style="--shiki-light:#24292e;--shiki-dark:#e1e4e8;">            raise ValueError(&quot;memory_budget_bytes must be nonnegative&quot;)</span></span>
<span class="line"><span style="--shiki-light:#24292e;--shiki-dark:#e1e4e8;">    compiler_options = deepcopy(compiler_options)</span></span>
<span class="line"></span>
<span class="line"><span style="--shiki-light:#24292e;--shiki-dark:#e1e4e8;">    # Calibration and execution must see the same bound values, even if the</span></span>
<span class="line"><span style="--shiki-light:#24292e;--shiki-dark:#e1e4e8;">    # caller later edits a host array. JAX arrays already have value semantics.</span></span>
<span class="line"><span style="--shiki-light:#24292e;--shiki-dark:#e1e4e8;">    immutable = {id(x): x for x in jax.tree_util.tree_leaves(prepared) if isinstance(x, jax.Array)}</span></span>
<span class="line"><span style="--shiki-light:#24292e;--shiki-dark:#e1e4e8;">    data = deepcopy(prepared, immutable)</span></span>
<span class="line"><span style="--shiki-light:#24292e;--shiki-dark:#e1e4e8;">    # The compiled program takes the data as a few flat arrays, also when the</span></span>
<span class="line"><span style="--shiki-light:#24292e;--shiki-dark:#e1e4e8;">    # caller passes a plain dict.</span></span>
<span class="line"><span style="--shiki-light:#24292e;--shiki-dark:#e1e4e8;">    if not isinstance(data, PreparedData):</span></span>
<span class="line"><span style="--shiki-light:#24292e;--shiki-dark:#e1e4e8;">        data = PreparedData(data)</span></span>
<span class="line"><span style="--shiki-light:#24292e;--shiki-dark:#e1e4e8;">    measure, layout_variants = None, None</span></span>
<span class="line"><span style="--shiki-light:#24292e;--shiki-dark:#e1e4e8;">    confirm_layouts = None</span></span>
<span class="line"><span style="--shiki-light:#24292e;--shiki-dark:#e1e4e8;">    programs = {}</span></span>
<span class="line"><span style="--shiki-light:#24292e;--shiki-dark:#e1e4e8;">    lock = RLock()</span></span>
<span class="line"></span>
<span class="line"><span style="--shiki-light:#24292e;--shiki-dark:#e1e4e8;">    def signature(positions):</span></span>
<span class="line"><span style="--shiki-light:#24292e;--shiki-dark:#e1e4e8;">        if not hasattr(positions, &quot;dtype&quot;):</span></span>
<span class="line"><span style="--shiki-light:#24292e;--shiki-dark:#e1e4e8;">            positions = np.asarray(positions)</span></span>
<span class="line"><span style="--shiki-light:#24292e;--shiki-dark:#e1e4e8;">        if not positions.shape or positions.shape[0] == 0:</span></span>
<span class="line"><span style="--shiki-light:#24292e;--shiki-dark:#e1e4e8;">            raise ValueError(&quot;positions must have a nonempty leading chain axis&quot;)</span></span>
<span class="line"><span style="--shiki-light:#24292e;--shiki-dark:#e1e4e8;">        dtype = jax.dtypes.canonicalize_dtype(positions.dtype)</span></span>
<span class="line"><span style="--shiki-light:#24292e;--shiki-dark:#e1e4e8;">        if not jnp.issubdtype(dtype, jnp.floating):</span></span>
<span class="line"><span style="--shiki-light:#24292e;--shiki-dark:#e1e4e8;">            raise TypeError(&quot;positions must have a real floating-point dtype&quot;)</span></span>
<span class="line"><span style="--shiki-light:#24292e;--shiki-dark:#e1e4e8;">        target = device</span></span>
<span class="line"><span style="--shiki-light:#24292e;--shiki-dark:#e1e4e8;">        if target is None:</span></span>
<span class="line"><span style="--shiki-light:#24292e;--shiki-dark:#e1e4e8;">            if isinstance(positions, jax.Array):</span></span>
<span class="line"><span style="--shiki-light:#24292e;--shiki-dark:#e1e4e8;">                devices = positions.devices()</span></span>
<span class="line"><span style="--shiki-light:#24292e;--shiki-dark:#e1e4e8;">                if len(devices) != 1:</span></span>
<span class="line"><span style="--shiki-light:#24292e;--shiki-dark:#e1e4e8;">                    raise ValueError(&quot;specify a device for sharded positions&quot;)</span></span>
<span class="line"><span style="--shiki-light:#24292e;--shiki-dark:#e1e4e8;">                target = next(iter(devices))</span></span>
<span class="line"><span style="--shiki-light:#24292e;--shiki-dark:#e1e4e8;">            else:</span></span>
<span class="line"><span style="--shiki-light:#24292e;--shiki-dark:#e1e4e8;">                # Respect jax.default_device for host positions.</span></span>
<span class="line"><span style="--shiki-light:#24292e;--shiki-dark:#e1e4e8;">                target = jax.config.jax_default_device</span></span>
<span class="line"><span style="--shiki-light:#24292e;--shiki-dark:#e1e4e8;">                if target is None or isinstance(target, str):</span></span>
<span class="line"><span style="--shiki-light:#24292e;--shiki-dark:#e1e4e8;">                    target = jax.local_devices(backend=target)[0]</span></span>
<span class="line"><span style="--shiki-light:#24292e;--shiki-dark:#e1e4e8;">        return (target, tuple(positions.shape), dtype, getattr(positions, &quot;weak_type&quot;, False)), positions</span></span>
<span class="line"></span>
<span class="line"><span style="--shiki-light:#24292e;--shiki-dark:#e1e4e8;">    def compile_program(chosen, key):</span></span>
<span class="line"><span style="--shiki-light:#24292e;--shiki-dark:#e1e4e8;">        target, shape, dtype, weak = key</span></span>
<span class="line"><span style="--shiki-light:#24292e;--shiki-dark:#e1e4e8;">        sharding = jax.sharding.SingleDeviceSharding(target)</span></span>
<span class="line"><span style="--shiki-light:#24292e;--shiki-dark:#e1e4e8;">        function = jax.tree_util.Partial(density)</span></span>
<span class="line"><span style="--shiki-light:#24292e;--shiki-dark:#e1e4e8;">        batch = jax.jit(_rk_batched_gradient, in_shardings=sharding,</span></span>
<span class="line"><span style="--shiki-light:#24292e;--shiki-dark:#e1e4e8;">                        compiler_options=compiler_options)</span></span>
<span class="line"><span style="--shiki-light:#24292e;--shiki-dark:#e1e4e8;">        abstract_positions = jax.ShapeDtypeStruct(shape, dtype, sharding=sharding, weak_type=weak)</span></span>
<span class="line"><span style="--shiki-light:#24292e;--shiki-dark:#e1e4e8;">        program = batch.lower(function, abstract_positions, chosen).compile()</span></span>
<span class="line"><span style="--shiki-light:#24292e;--shiki-dark:#e1e4e8;">        if memory_budget_bytes is not None:</span></span>
<span class="line"><span style="--shiki-light:#24292e;--shiki-dark:#e1e4e8;">            try:</span></span>
<span class="line"><span style="--shiki-light:#24292e;--shiki-dark:#e1e4e8;">                stats = program.memory_analysis()</span></span>
<span class="line"><span style="--shiki-light:#24292e;--shiki-dark:#e1e4e8;">            except NotImplementedError as error:</span></span>
<span class="line"><span style="--shiki-light:#24292e;--shiki-dark:#e1e4e8;">                raise MemoryError(&quot;backend cannot estimate gradient buffer bytes&quot;) from error</span></span>
<span class="line"><span style="--shiki-light:#24292e;--shiki-dark:#e1e4e8;">            size = getattr(stats, &quot;total_allocation_bytes&quot;, None)</span></span>
<span class="line"><span style="--shiki-light:#24292e;--shiki-dark:#e1e4e8;">            if size is None or size &lt; 0:</span></span>
<span class="line"><span style="--shiki-light:#24292e;--shiki-dark:#e1e4e8;">                raise MemoryError(&quot;backend did not report planned device buffer bytes&quot;)</span></span>
<span class="line"><span style="--shiki-light:#24292e;--shiki-dark:#e1e4e8;">            if size &gt; memory_budget_bytes:</span></span>
<span class="line"><span style="--shiki-light:#24292e;--shiki-dark:#e1e4e8;">                raise MemoryError(f&quot;gradient requires {size} planned bytes, budget is {memory_budget_bytes}&quot;)</span></span>
<span class="line"><span style="--shiki-light:#24292e;--shiki-dark:#e1e4e8;">        device_data = jax.device_put(chosen, target)</span></span>
<span class="line"><span style="--shiki-light:#24292e;--shiki-dark:#e1e4e8;">        return lambda positions: program(function, positions, device_data)</span></span>
<span class="line"></span>
<span class="line"><span style="--shiki-light:#24292e;--shiki-dark:#e1e4e8;">    supplied = (&quot;supplied&quot;, None, None, None)</span></span>
<span class="line"></span>
<span class="line"><span style="--shiki-light:#24292e;--shiki-dark:#e1e4e8;">    def alternatives():</span></span>
<span class="line"><span style="--shiki-light:#24292e;--shiki-dark:#e1e4e8;">        if layout_variants is not None:</span></span>
<span class="line"><span style="--shiki-light:#24292e;--shiki-dark:#e1e4e8;">            for name, groups, sequential, mode, chosen, _ in layout_variants(data, None):</span></span>
<span class="line"><span style="--shiki-light:#24292e;--shiki-dark:#e1e4e8;">                yield (name, groups, sequential, mode), chosen</span></span>
<span class="line"></span>
<span class="line"><span style="--shiki-light:#24292e;--shiki-dark:#e1e4e8;">    def candidates():</span></span>
<span class="line"><span style="--shiki-light:#24292e;--shiki-dark:#e1e4e8;">        yield supplied, data</span></span>
<span class="line"><span style="--shiki-light:#24292e;--shiki-dark:#e1e4e8;">        for layout, chosen in alternatives():</span></span>
<span class="line"><span style="--shiki-light:#24292e;--shiki-dark:#e1e4e8;">            if chosen is not data:</span></span>
<span class="line"><span style="--shiki-light:#24292e;--shiki-dark:#e1e4e8;">                yield layout, chosen</span></span>
<span class="line"></span>
<span class="line"><span style="--shiki-light:#24292e;--shiki-dark:#e1e4e8;">    def gradient(positions):</span></span>
<span class="line"><span style="--shiki-light:#24292e;--shiki-dark:#e1e4e8;">        key, positions = signature(positions)</span></span>
<span class="line"><span style="--shiki-light:#24292e;--shiki-dark:#e1e4e8;">        with lock:</span></span>
<span class="line"><span style="--shiki-light:#24292e;--shiki-dark:#e1e4e8;">            _, program = programs.get(key, (supplied, None))</span></span>
<span class="line"><span style="--shiki-light:#24292e;--shiki-dark:#e1e4e8;">            if program is None:</span></span>
<span class="line"><span style="--shiki-light:#24292e;--shiki-dark:#e1e4e8;">                failure = None</span></span>
<span class="line"><span style="--shiki-light:#24292e;--shiki-dark:#e1e4e8;">                for layout, chosen in candidates():</span></span>
<span class="line"><span style="--shiki-light:#24292e;--shiki-dark:#e1e4e8;">                    try:</span></span>
<span class="line"><span style="--shiki-light:#24292e;--shiki-dark:#e1e4e8;">                        program = compile_program(chosen, key)</span></span>
<span class="line"><span style="--shiki-light:#24292e;--shiki-dark:#e1e4e8;">                        result = jax.block_until_ready(program(jax.device_put(positions, key[0])))</span></span>
<span class="line"><span style="--shiki-light:#24292e;--shiki-dark:#e1e4e8;">                    except (MemoryError, jax.errors.JaxRuntimeError) as error:</span></span>
<span class="line"><span style="--shiki-light:#24292e;--shiki-dark:#e1e4e8;">                        if not isinstance(error, MemoryError) and &quot;RESOURCE_EXHAUSTED&quot; not in str(error):</span></span>
<span class="line"><span style="--shiki-light:#24292e;--shiki-dark:#e1e4e8;">                            raise</span></span>
<span class="line"><span style="--shiki-light:#24292e;--shiki-dark:#e1e4e8;">                        failure = str(error)</span></span>
<span class="line"><span style="--shiki-light:#24292e;--shiki-dark:#e1e4e8;">                        program = None</span></span>
<span class="line"><span style="--shiki-light:#24292e;--shiki-dark:#e1e4e8;">                        continue</span></span>
<span class="line"><span style="--shiki-light:#24292e;--shiki-dark:#e1e4e8;">                    programs[key] = layout, program</span></span>
<span class="line"><span style="--shiki-light:#24292e;--shiki-dark:#e1e4e8;">                    return result</span></span>
<span class="line"><span style="--shiki-light:#24292e;--shiki-dark:#e1e4e8;">                raise MemoryError(f&quot;no gradient layout fit on {key[0]}: {failure}&quot;)</span></span>
<span class="line"><span style="--shiki-light:#24292e;--shiki-dark:#e1e4e8;">        return program(jax.device_put(positions, key[0]))</span></span>
<span class="line"></span>
<span class="line"><span style="--shiki-light:#24292e;--shiki-dark:#e1e4e8;">    def same_as_supplied(chosen):</span></span>
<span class="line"><span style="--shiki-light:#24292e;--shiki-dark:#e1e4e8;">        # Selectors share the bound model data. Compare only changed layout</span></span>
<span class="line"><span style="--shiki-light:#24292e;--shiki-dark:#e1e4e8;">        # metadata, including the members and widths of a caller&#39;s own groups.</span></span>
<span class="line"><span style="--shiki-light:#24292e;--shiki-dark:#e1e4e8;">        for name, value in chosen.items():</span></span>
<span class="line"><span style="--shiki-light:#24292e;--shiki-dark:#e1e4e8;">            original = data.get(name)</span></span>
<span class="line"><span style="--shiki-light:#24292e;--shiki-dark:#e1e4e8;">            if value is original:</span></span>
<span class="line"><span style="--shiki-light:#24292e;--shiki-dark:#e1e4e8;">                continue</span></span>
<span class="line"><span style="--shiki-light:#24292e;--shiki-dark:#e1e4e8;">            if name == &quot;_rk_plate_layout&quot;:</span></span>
<span class="line"><span style="--shiki-light:#24292e;--shiki-dark:#e1e4e8;">                value = {k: v for k, v in value.items() if v is not None}</span></span>
<span class="line"><span style="--shiki-light:#24292e;--shiki-dark:#e1e4e8;">                original = {k: v for k, v in (original or {}).items() if v is not None}</span></span>
<span class="line"><span style="--shiki-light:#24292e;--shiki-dark:#e1e4e8;">            leaves, tree = jax.tree_util.tree_flatten(value)</span></span>
<span class="line"><span style="--shiki-light:#24292e;--shiki-dark:#e1e4e8;">            others, other_tree = jax.tree_util.tree_flatten(original)</span></span>
<span class="line"><span style="--shiki-light:#24292e;--shiki-dark:#e1e4e8;">            if tree != other_tree or any(a is not b and not np.array_equal(a, b)</span></span>
<span class="line"><span style="--shiki-light:#24292e;--shiki-dark:#e1e4e8;">                                         for a, b in zip(leaves, others)):</span></span>
<span class="line"><span style="--shiki-light:#24292e;--shiki-dark:#e1e4e8;">                return False</span></span>
<span class="line"><span style="--shiki-light:#24292e;--shiki-dark:#e1e4e8;">        return True</span></span>
<span class="line"></span>
<span class="line"><span style="--shiki-light:#24292e;--shiki-dark:#e1e4e8;">    def calibration_candidates(active):</span></span>
<span class="line"><span style="--shiki-light:#24292e;--shiki-dark:#e1e4e8;">        found = False</span></span>
<span class="line"><span style="--shiki-light:#24292e;--shiki-dark:#e1e4e8;">        for layout, chosen in alternatives():</span></span>
<span class="line"><span style="--shiki-light:#24292e;--shiki-dark:#e1e4e8;">            current = same_as_supplied(chosen) if active == supplied else layout == active</span></span>
<span class="line"><span style="--shiki-light:#24292e;--shiki-dark:#e1e4e8;">            found = found or current</span></span>
<span class="line"><span style="--shiki-light:#24292e;--shiki-dark:#e1e4e8;">            yield layout, chosen, current</span></span>
<span class="line"><span style="--shiki-light:#24292e;--shiki-dark:#e1e4e8;">        if not found:</span></span>
<span class="line"><span style="--shiki-light:#24292e;--shiki-dark:#e1e4e8;">            # A caller can supply a partition outside the default search.</span></span>
<span class="line"><span style="--shiki-light:#24292e;--shiki-dark:#e1e4e8;">            yield supplied, data, True</span></span>
<span class="line"></span>
<span class="line"><span style="--shiki-light:#24292e;--shiki-dark:#e1e4e8;">    def confirm(finalists, rows, steps):</span></span>
<span class="line"><span style="--shiki-light:#24292e;--shiki-dark:#e1e4e8;">        confirmed = confirm_layouts(finalists, rows, steps, 12)</span></span>
<span class="line"><span style="--shiki-light:#24292e;--shiki-dark:#e1e4e8;">        if not confirmed:</span></span>
<span class="line"><span style="--shiki-light:#24292e;--shiki-dark:#e1e4e8;">            return None</span></span>
<span class="line"><span style="--shiki-light:#24292e;--shiki-dark:#e1e4e8;">        confirmed.sort(key=lambda k: rows[k][&quot;confirmation_median_seconds&quot;])</span></span>
<span class="line"><span style="--shiki-light:#24292e;--shiki-dark:#e1e4e8;">        current = next((k for k in confirmed if rows[k][&quot;current&quot;]), None)</span></span>
<span class="line"><span style="--shiki-light:#24292e;--shiki-dark:#e1e4e8;">        if current is None:</span></span>
<span class="line"><span style="--shiki-light:#24292e;--shiki-dark:#e1e4e8;">            return confirmed[0], &quot;confirmation&quot;</span></span>
<span class="line"></span>
<span class="line"><span style="--shiki-light:#24292e;--shiki-dark:#e1e4e8;">        baseline = rows[current][&quot;confirmation_samples_seconds&quot;]</span></span>
<span class="line"><span style="--shiki-light:#24292e;--shiki-dark:#e1e4e8;">        median = rows[current][&quot;confirmation_median_seconds&quot;]</span></span>
<span class="line"><span style="--shiki-light:#24292e;--shiki-dark:#e1e4e8;">        for k in confirmed:</span></span>
<span class="line"><span style="--shiki-light:#24292e;--shiki-dark:#e1e4e8;">            if rows[k][&quot;confirmation_median_seconds&quot;] &gt;= median:</span></span>
<span class="line"><span style="--shiki-light:#24292e;--shiki-dark:#e1e4e8;">                break</span></span>
<span class="line"><span style="--shiki-light:#24292e;--shiki-dark:#e1e4e8;">            samples = rows[k][&quot;confirmation_samples_seconds&quot;]</span></span>
<span class="line"><span style="--shiki-light:#24292e;--shiki-dark:#e1e4e8;">            if sum(a &lt; b for a, b in zip(samples, baseline)) &gt;= 10:</span></span>
<span class="line"><span style="--shiki-light:#24292e;--shiki-dark:#e1e4e8;">                return k, &quot;paired_win&quot;</span></span>
<span class="line"><span style="--shiki-light:#24292e;--shiki-dark:#e1e4e8;">        return current, &quot;retain_current&quot;</span></span>
<span class="line"></span>
<span class="line"><span style="--shiki-light:#24292e;--shiki-dark:#e1e4e8;">    def select(rows, steps):</span></span>
<span class="line"><span style="--shiki-light:#24292e;--shiki-dark:#e1e4e8;">        order = sorted(steps, key=lambda k: rows[k][&quot;median_seconds&quot;])</span></span>
<span class="line"><span style="--shiki-light:#24292e;--shiki-dark:#e1e4e8;">        quartiles = {k: np.percentile(rows[k][&quot;samples_seconds&quot;], (25, 75)) for k in order}</span></span>
<span class="line"><span style="--shiki-light:#24292e;--shiki-dark:#e1e4e8;">        while order:</span></span>
<span class="line"><span style="--shiki-light:#24292e;--shiki-dark:#e1e4e8;">            low, high = quartiles[order[0]]</span></span>
<span class="line"><span style="--shiki-light:#24292e;--shiki-dark:#e1e4e8;">            finalists = [k for k in order if quartiles[k][0] &lt;= high and low &lt;= quartiles[k][1]]</span></span>
<span class="line"><span style="--shiki-light:#24292e;--shiki-dark:#e1e4e8;">            if len(finalists) == 1:</span></span>
<span class="line"><span style="--shiki-light:#24292e;--shiki-dark:#e1e4e8;">                return finalists[0], &quot;pilot&quot;</span></span>
<span class="line"></span>
<span class="line"><span style="--shiki-light:#24292e;--shiki-dark:#e1e4e8;">            winner = confirm(finalists, rows, steps)</span></span>
<span class="line"><span style="--shiki-light:#24292e;--shiki-dark:#e1e4e8;">            if winner is not None:</span></span>
<span class="line"><span style="--shiki-light:#24292e;--shiki-dark:#e1e4e8;">                return winner</span></span>
<span class="line"><span style="--shiki-light:#24292e;--shiki-dark:#e1e4e8;">            # Every finalist ran out of memory. Compare the remaining pilots.</span></span>
<span class="line"><span style="--shiki-light:#24292e;--shiki-dark:#e1e4e8;">            order = [k for k in order if k in steps]</span></span>
<span class="line"><span style="--shiki-light:#24292e;--shiki-dark:#e1e4e8;">        errors = &quot;, &quot;.join(dict.fromkeys(row[&quot;error&quot;] for row in rows.values()))</span></span>
<span class="line"><span style="--shiki-light:#24292e;--shiki-dark:#e1e4e8;">        raise RuntimeError(f&quot;bind_gradient: no candidate ran on this device: {errors}&quot;)</span></span>
<span class="line"></span>
<span class="line"><span style="--shiki-light:#24292e;--shiki-dark:#e1e4e8;">    def calibrate(positions, repeats=3):</span></span>
<span class="line"><span style="--shiki-light:#24292e;--shiki-dark:#e1e4e8;">        repeats = index(repeats)</span></span>
<span class="line"><span style="--shiki-light:#24292e;--shiki-dark:#e1e4e8;">        if repeats &lt; 1:</span></span>
<span class="line"><span style="--shiki-light:#24292e;--shiki-dark:#e1e4e8;">            raise ValueError(&quot;repeats must be positive&quot;)</span></span>
<span class="line"><span style="--shiki-light:#24292e;--shiki-dark:#e1e4e8;">        if measure is None:</span></span>
<span class="line"><span style="--shiki-light:#24292e;--shiki-dark:#e1e4e8;">            gradient(positions)</span></span>
<span class="line"><span style="--shiki-light:#24292e;--shiki-dark:#e1e4e8;">            return []</span></span>
<span class="line"><span style="--shiki-light:#24292e;--shiki-dark:#e1e4e8;">        key, positions = signature(positions)</span></span>
<span class="line"></span>
<span class="line"><span style="--shiki-light:#24292e;--shiki-dark:#e1e4e8;">        with lock:</span></span>
<span class="line"><span style="--shiki-light:#24292e;--shiki-dark:#e1e4e8;">            active, program = programs.get(key, (supplied, None))</span></span>
<span class="line"><span style="--shiki-light:#24292e;--shiki-dark:#e1e4e8;">            batch = jax.device_put(positions, key[0])</span></span>
<span class="line"><span style="--shiki-light:#24292e;--shiki-dark:#e1e4e8;">            rows, steps = {}, {}</span></span>
<span class="line"><span style="--shiki-light:#24292e;--shiki-dark:#e1e4e8;">            for layout, chosen, current in calibration_candidates(active):</span></span>
<span class="line"><span style="--shiki-light:#24292e;--shiki-dark:#e1e4e8;">                def build():</span></span>
<span class="line"><span style="--shiki-light:#24292e;--shiki-dark:#e1e4e8;">                    if current and program is not None:</span></span>
<span class="line"><span style="--shiki-light:#24292e;--shiki-dark:#e1e4e8;">                        return partial(program, batch)</span></span>
<span class="line"><span style="--shiki-light:#24292e;--shiki-dark:#e1e4e8;">                    bound_data = data if current and active == supplied else chosen</span></span>
<span class="line"><span style="--shiki-light:#24292e;--shiki-dark:#e1e4e8;">                    executable = compile_program(bound_data, key)</span></span>
<span class="line"><span style="--shiki-light:#24292e;--shiki-dark:#e1e4e8;">                    return partial(executable, batch)</span></span>
<span class="line"><span style="--shiki-light:#24292e;--shiki-dark:#e1e4e8;">                step, row = measure(layout, len(positions), build, repeats)</span></span>
<span class="line"><span style="--shiki-light:#24292e;--shiki-dark:#e1e4e8;">                row.update(current=current, confirmation_samples_seconds=[], confirmation_median_seconds=None)</span></span>
<span class="line"><span style="--shiki-light:#24292e;--shiki-dark:#e1e4e8;">                rows[layout] = row</span></span>
<span class="line"><span style="--shiki-light:#24292e;--shiki-dark:#e1e4e8;">                if step is not None:</span></span>
<span class="line"><span style="--shiki-light:#24292e;--shiki-dark:#e1e4e8;">                    steps[layout] = step</span></span>
<span class="line"><span style="--shiki-light:#24292e;--shiki-dark:#e1e4e8;">                    row[&quot;seconds&quot;] = row[&quot;median_seconds&quot;]</span></span>
<span class="line"><span style="--shiki-light:#24292e;--shiki-dark:#e1e4e8;">                row[&quot;fit_seconds&quot;] = row[&quot;seconds&quot;]</span></span>
<span class="line"><span style="--shiki-light:#24292e;--shiki-dark:#e1e4e8;">            winner, reason = select(rows, steps)</span></span>
<span class="line"><span style="--shiki-light:#24292e;--shiki-dark:#e1e4e8;">            programs[key] = winner, steps[winner].func</span></span>
<span class="line"><span style="--shiki-light:#24292e;--shiki-dark:#e1e4e8;">            first = rows.pop(winner)</span></span>
<span class="line"><span style="--shiki-light:#24292e;--shiki-dark:#e1e4e8;">            first[&quot;selection_reason&quot;] = reason</span></span>
<span class="line"><span style="--shiki-light:#24292e;--shiki-dark:#e1e4e8;">            return [first, *sorted(rows.values(), key=lambda r: (r[&quot;error&quot;] is not None, r[&quot;seconds&quot;]))]</span></span>
<span class="line"></span>
<span class="line"><span style="--shiki-light:#24292e;--shiki-dark:#e1e4e8;">    gradient.calibrate = calibrate</span></span>
<span class="line"><span style="--shiki-light:#24292e;--shiki-dark:#e1e4e8;">    return gradient</span></span></code></pre></div><p>After <code>write(&quot;matrix_model.py&quot;, host_source)</code>, run <code>python examples/jax_translations.py matrix_model.py</code> with a Python that has JAX and SciPy. This consumer checks the result and gradient against SciPy and that preparation returns NumPy values:</p><div class="vp-raw-html"><div class="markdown"><pre><code class="language-python">&quot;&quot;&quot;Run with: python examples/jax_translations.py matrix_model.py&quot;&quot;&quot;
import importlib.util
import sys

import jax
import numpy as np
from scipy.linalg import expm

spec &#61; importlib.util.spec_from_file_location&#40;&quot;matrix_model&quot;, sys.argv&#91;1&#93;&#41;
model &#61; importlib.util.module_from_spec&#40;spec&#41;
spec.loader.exec_module&#40;model&#41;

A &#61; np.array&#40;&#91;&#91;0.0, 0.2&#93;, &#91;-0.3, 0.1&#93;&#93;&#41;
before &#61; A.copy&#40;&#41;
prepared &#61; model.prepare_data&#40;A&#61;A&#41;
assert prepared and all&#40;isinstance&#40;v, &#40;np.ndarray, np.generic&#41;&#41; for v in prepared.values&#40;&#41;&#41;
np.testing.assert_array_equal&#40;A, before&#41;
value &#61; jax.jit&#40;model.kernel&#41;&#40;0.7, **prepared&#41;
gradient &#61; jax.grad&#40;lambda scale: model.kernel&#40;scale, **prepared&#41;&#41;&#40;0.7&#41;
np.testing.assert_allclose&#40;value, 0.7 * expm&#40;A&#41;.sum&#40;&#41;, rtol&#61;1e-12&#41;
np.testing.assert_allclose&#40;gradient, expm&#40;A&#41;.sum&#40;&#41;, rtol&#61;1e-12&#41;
print&#40;&quot;Host preparation and device value/gradient agree with SciPy.&quot;&#41;
</code></pre>
</div></div><p>The repository&#39;s JAX tests execute these examples with <code>RK_JAX_PYTHON</code> enabled: direct and wrapped calls, matrix rank, changed sizes, host preparation, and ordinary gradients against native Julia. The documentation build executes the Julia examples; it displays the Python consumer&#39;s source.</p>`,13)])}]]);export{l as __pageData,f as default};