"""The mock of Anthropic's API the brain's end-to-end tests run against, on the Mac and on Linux, at the release they were
written against."""

MOCK_MODULE = "github.com/promptctl/mock-anthropic"
MOCK_RELEASE = "v0.1.0"
# [LAW:one-source-of-truth] the mock as `go install` names it: what every reader installs, keeps it under and keys it on.
MOCK = f"{MOCK_MODULE}@{MOCK_RELEASE}"
