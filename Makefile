.PHONY: test generate-coverage coverage install examples line heightmap format lint lint-changed fix verify setup-pre-commit clean

# Paths that require cleaning
install-dir = $(shell pwd)/install/tenodiff
build-dir = $(shell pwd)/build/tenodiff
coverage-dir = $(shell pwd)/coverage/tenodiff
example-install-dir = $(shell pwd)/install/example
example-build-dir = $(shell pwd)/build/example
heightmap-output-dir = $(shell pwd)/example/heightmap/output/

test:
	cmake -S . -B $(build-dir)
	cmake --build $(build-dir) --target test
	$(build-dir)/test/test

generate-coverage:
	cmake -S . -B $(build-dir) -DENABLE_COVERAGE=ON
	cmake --build $(build-dir) --target test
	$(build-dir)/test/test
	mkdir -p $(coverage-dir)
	lcov --capture --directory $(build-dir) --output-file $(coverage-dir)/coverage.info --ignore-errors inconsistent
	lcov --extract $(coverage-dir)/coverage.info $(this-dir)/src --output-file $(coverage-dir)/src-coverage.info --ignore-errors inconsistent
	genhtml $(coverage-dir)/src-coverage.info --output-directory $(coverage-dir) --ignore-errors inconsistent

coverage: generate-coverage
	xdg-open http://localhost:8080/index.html
	cd $(coverage-dir) && python3 -m http.server 8080

install:
	cmake -S . -B $(build-dir) -DCMAKE_INSTALL_PREFIX=$(install-dir)
	cmake --build $(build-dir) --target tenodiff
	cmake --install $(build-dir)

examples: install
	cmake -S ./example -B $(example-build-dir) -DCMAKE_INSTALL_PREFIX=$(example-install-dir) -DCMAKE_PREFIX_PATH=$(install-dir)
	cmake --build $(example-build-dir)
	cmake --install $(example-build-dir)

line: examples
	$(example-install-dir)/bin/line 0.86 4.3

heightmap: examples
	rm -rf $(heightmap-output-dir) && mkdir -p $(heightmap-output-dir)
	$(example-install-dir)/bin/heightmap $(example-install-dir)/data/heightmap/b42eb40cc0d4.pgm $(heightmap-output-dir)

format:
	find include example src test -type f \( -name "*.cpp" -o -name "*.hpp" \) | xargs --no-run-if-empty clang-format -i

lint:
	find include src -type f \( -name "*.cpp" -o -name "*.hpp" \) | xargs --no-run-if-empty -n 1 -P 8 clang-tidy -fix -p $(build-dir)
	find example -type f \( -name "*.cpp" -o -name "*.hpp" \) | xargs --no-run-if-empty -n 1 -P 8 clang-tidy -fix -p $(example-build-dir)

lint-changed:
	git diff --name-only --diff-filter=d HEAD | grep -E 'include/.*\.hpp$$|src/.*\.cpp$$|src/.*\.hpp$$' | xargs --no-run-if-empty -n 1 -P 8 clang-tidy -fix -p $(build-dir)
	git diff --name-only --diff-filter=d HEAD | grep -E 'example/.*\.cpp$$|example/.*\.hpp$$' | xargs --no-run-if-empty -n 1 -P 8 clang-tidy -fix -p $(example-build-dir)

fix: lint-changed format

verify:
	find include example src test -type f \( -name "*.cpp" -o -name "*.hpp" \) | xargs --no-run-if-empty clang-format --dry-run --Werror
	$(MAKE) generate-coverage
	lcov --summary $(coverage-dir)/src-coverage.info --fail-under-lines 100 --ignore-errors inconsistent
	git diff --name-only --diff-filter=d HEAD | grep -E 'include/.*\.hpp$$|src/.*\.cpp$$|src/.*\.hpp$$' | xargs --no-run-if-empty -n 1 -P 8 clang-tidy -p $(build-dir)
	git diff --name-only --diff-filter=d HEAD | grep -E 'example/.*\.cpp$$|example/.*\.hpp$$' | xargs --no-run-if-empty -n 1 -P 8 clang-tidy -p $(example-build-dir)

setup-pre-commit:
	echo "make verify" > .git/hooks/pre-commit
	chmod +x .git/hooks/pre-commit

clean:
	rm -rf $(build-dir) $(install-dir) $(coverage-dir) $(example-build-dir) $(example-install-dir) $(heightmap-output-dir)
