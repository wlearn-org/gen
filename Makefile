PYTHON ?= python3
NODE ?= node
NPM ?= npm
JOBS ?= 2
.PHONY: build-c build-js build-py test test-c test-js test-py test-browser
build-c:
	cmake -S . -B build -DCMAKE_BUILD_TYPE=Release
	cmake --build build -j$(JOBS)
build-js:
	cd js && $(NPM) run build && $(NPM) run build:browser
build-py:
	cd py && $(PYTHON) setup.py build_ext --inplace
test: test-c test-js test-py
test-c: build-c
	ctest --test-dir build --output-on-failure
test-js: build-js
	$(NODE) --test test/test.js test/test-table.js test/test-lifecycle.js
test-py: build-py build-js
	PYTHONPATH=py $(PYTHON) -m pytest py/tests -q
test-browser: build-js
	$(NODE) test/test-browser.js
