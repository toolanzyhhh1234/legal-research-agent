import os

# Building a task resolves its model roles, which creates API clients. Tests
# make no API calls, so a placeholder key is enough when .env is not loaded.
os.environ.setdefault("OPENROUTER_API_KEY", "test-placeholder")
