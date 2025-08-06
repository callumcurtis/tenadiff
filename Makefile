.PHONY: test format lint lint-changed fix generate-coverage verify coverage setup-pre-commit install clean

test:
	nix run .#test

format:
	find include src test -type f \( -name "*.cpp" -o -name "*.hpp" \) | xargs --no-run-if-empty clang-format -i

lint:
	find include src -type f \( -name "*.cpp" -o -name "*.hpp" \) | xargs --no-run-if-empty -n 1 -P 8 clang-tidy -fix

lint-changed:
	git diff --name-only --diff-filter=d HEAD | grep -E 'include/.*\.hpp$$|src/.*\.cpp$$|src/.*\.hpp$$' | xargs --no-run-if-empty -n 1 -P 8 clang-tidy -fix

fix: lint-changed format

generate-coverage:
	nix build .#coverage -o coverage

verify:
	find include src test -type f \( -name "*.cpp" -o -name "*.hpp" \) | xargs --no-run-if-empty clang-format --dry-run --Werror
	$(MAKE) generate-coverage
	lcov --summary coverage/coverage.info --fail-under-lines 100 --ignore-errors inconsistent
	git diff --name-only --diff-filter=d HEAD | grep -E 'include/.*\.hpp$$|src/.*\.cpp$$|src/.*\.hpp$$' | xargs --no-run-if-empty -n 1 -P 8 clang-tidy

coverage: generate-coverage
	xdg-open http://localhost:8080/index.html
	cd coverage && python3 -m http.server 8080

setup-pre-commit:
	echo "make verify" > .git/hooks/pre-commit
	chmod +x .git/hooks/pre-commit

install:
	cmake -S . -B build -DCMAKE_INSTALL_PREFIX=./install
	cmake --build build --target nanonet
	cmake --install build

clean:
	rm -rf build install coverage
