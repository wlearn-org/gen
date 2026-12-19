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
	$(NODE) --test test/test.js test/test-table.js test/test-lifecycle.js test/test-tasks.js test/test-series.js test/test-controls.js test/test-evaluation.js
test-py: build-py build-js
	PYTHONPATH=py $(PYTHON) -m pytest py/tests -q
test-browser: build-js
	$(NODE) test/test-browser.js

.PHONY: test-sanitize
SANITIZER_CC ?= clang
test-sanitize:
	mkdir -p build/sanitize
	@set -e; for src in test/test_*.c; do \
		exe="build/sanitize/$$(basename "$$src" .c)"; \
		echo "ASan/UBSan $$src"; \
		$(SANITIZER_CC) -std=c11 -O1 -Wall -Wextra -Wpedantic -Werror -fno-omit-frame-pointer \
		  -fsanitize=address,undefined -fno-sanitize-recover=all -fno-pie -no-pie \
		  -Isrc src/*.c "$$src" -lm -o "$$exe"; \
		ASAN_OPTIONS=detect_leaks=1:halt_on_error=1 UBSAN_OPTIONS=halt_on_error=1 "$$exe"; \
	done
