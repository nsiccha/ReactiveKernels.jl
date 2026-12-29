# Installs the JAX that the tests of ReactiveKernelsJAX run, and tells them which Python has it.
set -e
python -m pip install -q "scipy==1.18.1" "equinox==0.13.8" "diffrax==0.7.2" \
  "jaxlib @ https://github.com/nsiccha/jax/releases/download/jaxlib-v0.12.2-nsiccha.zeta2/jaxlib-0.12.2%2Bnsiccha.zeta2-cp314-cp314-manylinux_2_27_x86_64.whl#sha256=1ca082007767dc0759af4297edf0a59422709f35f86614ea6b6fd7fd8c1c2ccb" \
  "jax @ git+https://github.com/nsiccha/jax@d9060efacb6acdeebb650b6a57f6eb9b34c3f1e4"
python -c "from jax.experimental import checkify; checkify.Error.has_error"
echo "RK_JAX_PYTHON=$(python -c 'import sys; print(sys.executable)')" >> "$GITHUB_ENV"
