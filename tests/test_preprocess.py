import json
import re
from pathlib import Path

import pytest

from src.preprocess import build_ticket_text, sanitize, tokenize

ERROR_CODES = [
    "HTTP 429",
    "HTTP 503",
    "CrashLoopBackOff",
    "RESOURCE_EXHAUSTED",
    "PERMISSION_DENIED",
    "DEADLINE_EXCEEDED",
    "OOMKilled",
    "exit code 137",
    "ImagePullBackOff",
    "UNAVAILABLE",
]


class TestIpMasking:
    @pytest.mark.parametrize(
        "ip", ["10.0.0.1", "192.168.10.254", "172.16.5.9", "34.120.7.88", "255.255.255.255"]
    )
    def test_ipv4_is_masked(self, ip):
        assert sanitize(f"connect to {ip}:443 failed") == "connect to [IP_ADDRESS]:443 failed"

    def test_cidr_suffix_is_kept(self):
        assert sanitize("allow 10.8.0.0/24 ingress") == "allow [IP_ADDRESS]/24 ingress"

    def test_ip_at_end_of_sentence(self):
        assert sanitize("peer is 10.1.2.3.") == "peer is [IP_ADDRESS]."

    @pytest.mark.parametrize(
        "text", ["version 1.28.3", "build 1.2.3.4.5", "256.1.1.1", "300.2.2.2"]
    )
    def test_non_ip_dotted_numbers_untouched(self, text):
        assert "[IP_ADDRESS]" not in sanitize(text)

    @pytest.mark.parametrize("ip", ["2001:db8::ff00:42:8329", "fe80::1", "::1"])
    def test_ipv6_is_masked(self, ip):
        assert sanitize(f"source {ip} dropped") == "source [IP_ADDRESS] dropped"

    def test_ipv6_at_end_of_sentence(self):
        assert sanitize("source was 2001:db8::1.") == "source was [IP_ADDRESS]."

    @pytest.mark.parametrize(
        "text", ["at 10:42:17 UTC", "mac aa:bb:cc:dd:ee:ff", "ratio 3:1", "Error::"]
    )
    def test_timestamps_macs_and_scope_operators_untouched(self, text):
        assert "[IP_ADDRESS]" not in sanitize(text)


class TestEmailMasking:
    def test_personal_email_masked(self):
        out = sanitize("Reply to maria.garcia@acme-retail.com please")
        assert out == "Reply to [EMAIL] please"

    def test_plus_addressing_and_subdomains(self):
        assert sanitize("a.b+tag@mail.eu.example.co.uk") == "[EMAIL]"

    def test_service_account_gets_its_own_mask(self):
        out = sanitize("denied for svc-etl@acme-prod-1234.iam.gserviceaccount.com today")
        assert out == "denied for [SERVICE_ACCOUNT] today"

    def test_default_compute_service_account(self):
        out = sanitize("123456789012-compute@developer.gserviceaccount.com")
        assert out == "[SERVICE_ACCOUNT]"


class TestProjectNumberMasking:
    def test_projects_path(self):
        out = sanitize("projects/123456789012/secrets/db-password/versions/latest")
        assert out == "projects/[PROJECT_NUMBER]/secrets/db-password/versions/latest"

    def test_labelled_project_number(self):
        assert sanitize("Project number: 123456789012") == "Project number: [PROJECT_NUMBER]"
        assert sanitize("project_number=123456789012") == "project_number=[PROJECT_NUMBER]"

    def test_bare_twelve_digit_number(self):
        assert sanitize("in project 123456789012.") == "in project [PROJECT_NUMBER]."

    def test_job_ids_and_epoch_millis_survive(self):
        text = "customJobs/7384920173648291837 started at 1701234567890"
        assert sanitize(text) == text

    def test_alphanumeric_project_id_is_not_a_number(self):
        assert sanitize("project acme-retail-prod-4821") == "project acme-retail-prod-4821"


class TestTechnicalSignalIsPreserved:
    @pytest.mark.parametrize("code", ERROR_CODES)
    def test_error_code_survives_alongside_pii(self, code):
        raw = f"{code} from 10.1.2.3 for maria@acme.com in projects/123456789012/x"
        out = sanitize(raw)
        assert code in out
        assert "10.1.2.3" not in out and "maria@acme.com" not in out and "123456789012" not in out

    def test_full_ticket_round_trip(self):
        raw = (
            "Subject line\n\nRESOURCE_EXHAUSTED: Quota exceeded. HTTP 429\n"
            "Node 10.73.149.110 reports CrashLoopBackOff\n"
            "Contact: priya.iyer@globex-fin.com (project number 987654321098)"
        )
        out = sanitize(raw)
        for keep in ("RESOURCE_EXHAUSTED", "HTTP 429", "CrashLoopBackOff"):
            assert keep in out
        for gone in ("10.73.149.110", "priya.iyer@globex-fin.com", "987654321098"):
            assert gone not in out


class TestGeneralBehaviour:
    def test_idempotent(self):
        raw = "x 10.0.0.1 y a@b.com z projects/123456789012/a HTTP 429"
        once = sanitize(raw)
        assert sanitize(once) == once

    def test_empty_and_whitespace(self):
        assert sanitize("") == ""
        assert sanitize("   \n\t ") == ""

    def test_whitespace_is_normalised_but_newlines_kept(self):
        assert sanitize("a   b\t\tc\n\n\n\nd") == "a b c\n\nd"

    def test_build_ticket_text_joins_and_sanitises(self):
        out = build_ticket_text("Down at 10.0.0.1", "mail me: a@b.com")
        assert out == "Down at [IP_ADDRESS]\nmail me: [EMAIL]"

    def test_tokenize_keeps_error_enums_and_drops_numbers(self):
        assert tokenize("RESOURCE_EXHAUSTED HTTP 429 CrashLoopBackOff") == [
            "resource_exhausted",
            "http",
            "crashloopbackoff",
        ]


def test_no_pii_survives_on_generated_tickets(tickets_path):
    """Property check over a few hundred realistic tickets."""
    ipv4 = re.compile(r"\b(?:\d{1,3}\.){3}\d{1,3}\b")
    email = re.compile(r"[\w.+-]+@[\w-]+\.[\w.]+")
    twelve = re.compile(r"(?<!\d)\d{12}(?!\d)")
    with Path(tickets_path).open() as fh:
        rows = [json.loads(line) for line in fh]
    for row in rows:
        out = sanitize(f"{row['subject']}\n{row['body']}")
        assert not ipv4.search(out), out
        assert not email.search(out), out
        assert not twelve.search(out), out
