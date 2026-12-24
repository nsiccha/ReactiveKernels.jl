# Changelog

## 0.1.2

- **Fixed:** `js_source` did not return for a helper that calls itself with
  argument types that grow at every call, as a tuple that collects values does. It
  now refuses with an error that names the helper, after 100 such calls. A helper
  that calls itself with the same types is still translated. This needs
  ReactiveKernels 0.2.312.

## 0.1.1

- The JavaScript generator's files are in this package now: `js_source`,
  `js_run` and `js_driver` work once it is loaded. The declared names are the
  same. Its extensions translate the functions of AbstractFFTs, FourierTools and
  SpecialFunctions. This needs ReactiveKernels 0.2.304.

## 0.1.0

- The package exists. It loads ReactiveKernels, whose generator it names, and
  declares the functions another package may use or add methods to. The
  generator's files are still in ReactiveKernels and move here later; the names
  stay.
