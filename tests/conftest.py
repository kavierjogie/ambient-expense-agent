# Copyright 2026 Google LLC
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     https://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

import os
import sys
from unittest.mock import MagicMock

# Mock google.auth.default BEFORE any other module (like vertexai/aiplatform) is imported.
import google.auth


def mock_google_auth_default(*args, **kwargs):
    mock_cred = MagicMock()
    return mock_cred, "mock-project-id"


google.auth.default = mock_google_auth_default

# Set default environment variables for testing
os.environ["GOOGLE_CLOUD_PROJECT"] = "mock-project-id"
os.environ["GOOGLE_CLOUD_LOCATION"] = "us-east1"
os.environ["GOOGLE_GENAI_USE_VERTEXAI"] = "True"

# Mock google.cloud.logging
mock_logging_client = MagicMock()
mock_logger = MagicMock()
mock_logging_client.logger.return_value = mock_logger

sys.modules["google.cloud.logging"] = MagicMock()
import google.cloud.logging as google_cloud_logging  # noqa: E402

google_cloud_logging.Client = MagicMock(return_value=mock_logging_client)
