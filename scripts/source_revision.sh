# Shared source provenance for launcher environment variables.
# Source this file, then call: source_revision <repository-root>
source_revision() {
    local repo=$1
    local revision
    local dirty=

    revision=$(git -C "${repo}" rev-parse --short HEAD) || return 1
    if ! git -C "${repo}" diff --quiet --ignore-submodules=none -- ||
        ! git -C "${repo}" diff --cached --quiet --ignore-submodules=none -- ||
        [[ -n "$(git -C "${repo}" ls-files --others --exclude-standard)" ]]; then
        dirty=-dirty
    fi
    printf '%s%s' "${revision}" "${dirty}"
}
