intitla code


lnjknknkjnk
\

yugyijuiju0
"""
Bank Receipt Verification Engine v2.1 (Sri Lankan bank / wallet receipts)
========================================================================

Produces a *risk assessment* for an uploaded receipt image and manages
eMerchantLK duplicate detection, merchant verdicts, and Global Buyer Trust Scores.
Treat the OCR/forensic output as triage for merchant verification, not as proof
that funds settled in your bank account.

Install (Python 3.9+):
    pip install fastapi "uvicorn[standard]" python-multipart pillow imagehash \
        opencv-python-headless numpy python-dateutil paddlepaddle paddleocr

Run (the OCR model is loaded once per worker process):
    uvicorn main:app --workers 1

Environment variables (all optional):
    MAX_UPLOAD_BYTES, MAX_PIXELS, MAX_RECEIPT_AGE_DAYS, RECEIPT_DB_PATH,
    LOW_TRUST_THRESHOLD, PHASH_SCAN_LIMIT
"""
from __future__ import annotations
from PIL import ExifTags, Image, ImageChops, ImageOps
from paddleocr import PaddleOCR
from fastapi.concurrency import run_in_threadpool
from fastapi.middleware.cors import CORSMiddleware
from fastapi import FastAPI, File, Form, HTTPException, Request, UploadFile
from dateutil import parser as date_parser
import numpy as np
import imagehash
import cv2

import hashlib
import io
import logging
import os
import re
import sqlite3
import threading
import time
import uuid
from collections.abc import Mapping, Iterable
from typing import Any, cast
from contextlib import asynccontextmanager
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
from decimal import Decimal, InvalidOperation
from typing import Any, Optional
from __future__ import annotations

import hashlib
import io
import logging
import os
import re
import sqlite3
import threading
import time
import uuid
from collections.abc import Iterable, Mapping
from contextlib import asynccontextmanager
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
from decimal import Decimal, InvalidOperation
from typing import Any, Optional, cast

import cv2
import imagehash
import numpy as np
from dateutil.parser import parse as parse_dt
from fastapi import FastAPI, File, Form, HTTPException, Request, UploadFile
from fastapi.concurrency import run_in_threadpool
from fastapi.middleware.cors import CORSMiddleware
from paddleocr import PaddleOCR
from PIL import ExifTags, Image, ImageChops, ImageOps