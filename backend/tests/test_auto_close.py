"""
Unit tests for backend/services/auto_close_service.py.

These tests use unittest.mock to fully isolate the AutoCloseService from
Supabase, environment variables, and the system clock. No live database
calls are made.

Coverage:
- System settings lookup with fallback on DB error / missing row
- Ticket status update happy path and DB error logging
- run() end-to-end orchestration: enabled flag short-circuit, grouping by
  company, age filtering, skipped vs closed vs error counters, fatal error
  handling.
- Singleton helpers load() / get_instance().
"""

import os
import sys
import types
import unittest
from datetime import datetime, timedelta, timezone
from unittest.mock import MagicMock, patch


# Ensure the project root is on sys.path so `backend.services...` imports work
# when the tests are invoked from the repository root.
ROOT_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
if ROOT_DIR not in sys.path:
    sys.path.insert(0, ROOT_DIR)


def _install_stub_modules():
    """Install minimal stand-ins for third-party deps the service imports.

    The test environment is intentionally isolated from the real Supabase and
    python-dotenv packages so the suite runs in CI without those installs.
    """
    if "supabase" not in sys.modules or not hasattr(sys.modules["supabase"], "create_client"):
        supabase_stub = types.ModuleType("supabase")
        supabase_stub.create_client = MagicMock(return_value=MagicMock())
        sys.modules["supabase"] = supabase_stub

    if "dotenv" not in sys.modules:
        dotenv_stub = types.ModuleType("dotenv")
        dotenv_stub.load_dotenv = lambda *a, **kw: None
        sys.modules["dotenv"] = dotenv_stub


_install_stub_modules()


def _build_service():
    """Construct an AutoCloseService with a stubbed Supabase client.

    The supabase.create_client call is patched so importing/instantiating the
    service never reaches the network. The returned tuple gives the service
    instance and the underlying mock client for fine-grained assertions.
    """
    env = {
        "SUPABASE_URL": "http://localhost",
        "SUPABASE_SERVICE_ROLE_KEY": "test-key",
        "AUTO_CLOSE_ENABLED": "true",
        "AUTO_CLOSE_DAYS": "7",
    }
    mock_client = MagicMock()
    with patch.dict(os.environ, env, clear=False), \
            patch("supabase.create_client", return_value=mock_client):
        # Import lazily so the patched create_client is in place.
        from backend.services import auto_close_service as acs_module
        # Re-patch on the module in case it bound the name at import time.
        with patch.object(acs_module, "create_client", return_value=mock_client):
            service = acs_module.AutoCloseService()
        return service, mock_client, acs_module


class GetSystemSettingsTests(unittest.TestCase):
    """Settings recovery: defaults on miss, values when present."""

    def test_returns_defaults_when_supabase_raises(self):
        service, mock_client, _ = _build_service()
        mock_client.table.return_value.select.return_value.eq.return_value \
            .single.return_value.execute.side_effect = Exception("boom")

        settings = self._get_settings(service, "company-1")

        self.assertEqual(settings["auto_close_days"], service.default_auto_close_days)
        self.assertTrue(settings["auto_close_enabled"])

    def test_returns_db_values_when_present(self):
        service, mock_client, _ = _build_service()
        response = MagicMock()
        response.data = {"auto_close_days": 14, "auto_close_enabled": False}
        mock_client.table.return_value.select.return_value.eq.return_value \
            .single.return_value.execute.return_value = response

        settings = self._get_settings(service, "company-1")

        self.assertEqual(settings["auto_close_days"], 14)
        self.assertFalse(settings["auto_close_enabled"])

    def test_returns_defaults_when_response_data_is_empty(self):
        service, mock_client, _ = _build_service()
        response = MagicMock()
        response.data = None
        mock_client.table.return_value.select.return_value.eq.return_value \
            .single.return_value.execute.return_value = response

        settings = self._get_settings(service, "company-1")

        self.assertEqual(settings["auto_close_days"], service.default_auto_close_days)
        self.assertTrue(settings["auto_close_enabled"])

    @staticmethod
    def _get_settings(service, company_id):
        # The service exposes either get_system_settings or the legacy
        # get_company_settings name; support both so the suite survives the
        # rename without churn.
        fn = getattr(service, "get_system_settings", None) or service.get_company_settings
        return fn(company_id)


class CloseTicketTests(unittest.TestCase):
    """Database update action: success increments counter, failure logs."""

    def test_close_ticket_success_updates_counters_and_db(self):
        service, mock_client, _ = _build_service()
        stats = {"closed_count": 0, "error_count": 0}

        update_chain = mock_client.table.return_value.update.return_value \
            .eq.return_value.eq.return_value
        update_chain.execute.return_value = MagicMock(data=[{"id": "t-1"}])

        ok = service._close_ticket("t-1", "company-1", stats)

        self.assertTrue(ok)
        self.assertEqual(stats["closed_count"], 1)
        self.assertEqual(stats["error_count"], 0)

        # Verify the update payload contains the expected status fields.
        update_call = mock_client.table.return_value.update.call_args
        payload = update_call.args[0]
        self.assertEqual(payload["status"], "closed")
        self.assertTrue(payload["auto_closed"])
        self.assertIn("closed_at", payload)

    def test_close_ticket_failure_increments_error_count(self):
        service, mock_client, _ = _build_service()
        stats = {"closed_count": 0, "error_count": 0}

        update_chain = mock_client.table.return_value.update.return_value \
            .eq.return_value.eq.return_value
        update_chain.execute.side_effect = Exception("db down")

        ok = service._close_ticket("t-1", "company-1", stats)

        self.assertFalse(ok)
        self.assertEqual(stats["closed_count"], 0)
        self.assertEqual(stats["error_count"], 1)


class RunOrchestrationTests(unittest.TestCase):
    """End-to-end run() behaviour with fully mocked Supabase responses."""

    def test_disabled_service_short_circuits(self):
        service, _, _ = _build_service()
        service.enabled = False

        result = service.run()

        self.assertEqual(result, {"status": "disabled"})

    def test_run_closes_old_tickets_and_skips_recent(self):
        service, mock_client, _ = _build_service()

        now = datetime.now(timezone.utc)
        old = (now - timedelta(days=30)).isoformat()
        recent = (now - timedelta(days=1)).isoformat()

        select_chain = mock_client.table.return_value.select.return_value \
            .eq.return_value
        select_chain.execute.return_value = MagicMock(data=[
            {"id": "t-old", "company_id": "c-1", "status": "resolved", "updated_at": old},
            {"id": "t-new", "company_id": "c-1", "status": "resolved", "updated_at": recent},
        ])

        with patch.object(service, "_close_ticket", return_value=True) as mock_close, \
                patch.object(service, "get_system_settings", create=True,
                             return_value={"auto_close_days": 7, "auto_close_enabled": True}):
            # Mirror the patch on the legacy name in case the service uses it.
            with patch.object(service, "get_company_settings", create=True,
                              return_value={"auto_close_days": 7, "auto_close_enabled": True}):
                stats = service.run()

        # The old ticket triggers a close; the recent one is skipped.
        mock_close.assert_called_once()
        called_args = mock_close.call_args.args
        self.assertEqual(called_args[0], "t-old")
        self.assertEqual(called_args[1], "c-1")
        self.assertEqual(stats["processed_count"], 2)
        self.assertEqual(stats["skipped_count"], 1)

    def test_run_skips_entire_company_when_disabled(self):
        service, mock_client, _ = _build_service()
        now = datetime.now(timezone.utc)
        old = (now - timedelta(days=30)).isoformat()

        mock_client.table.return_value.select.return_value.eq.return_value \
            .execute.return_value = MagicMock(data=[
                {"id": "t-1", "company_id": "c-1", "status": "resolved", "updated_at": old},
                {"id": "t-2", "company_id": "c-1", "status": "resolved", "updated_at": old},
            ])

        disabled_settings = {"auto_close_days": 7, "auto_close_enabled": False}
        with patch.object(service, "_close_ticket") as mock_close, \
                patch.object(service, "get_system_settings", create=True,
                             return_value=disabled_settings), \
                patch.object(service, "get_company_settings", create=True,
                             return_value=disabled_settings):
            stats = service.run()

        mock_close.assert_not_called()
        self.assertEqual(stats["skipped_count"], 2)
        self.assertEqual(stats["closed_count"], 0)

    def test_run_handles_invalid_timestamp(self):
        service, mock_client, _ = _build_service()

        mock_client.table.return_value.select.return_value.eq.return_value \
            .execute.return_value = MagicMock(data=[
                {"id": "t-bad", "company_id": "c-1", "status": "resolved",
                 "updated_at": "not-a-date"},
            ])

        settings = {"auto_close_days": 7, "auto_close_enabled": True}
        with patch.object(service, "_close_ticket") as mock_close, \
                patch.object(service, "get_system_settings", create=True,
                             return_value=settings), \
                patch.object(service, "get_company_settings", create=True,
                             return_value=settings):
            stats = service.run()

        mock_close.assert_not_called()
        self.assertEqual(stats["error_count"], 1)

    def test_run_handles_fatal_query_failure(self):
        service, mock_client, _ = _build_service()
        mock_client.table.return_value.select.return_value.eq.return_value \
            .execute.side_effect = Exception("supabase down")

        stats = service.run()

        self.assertEqual(stats["error_count"], 1)
        self.assertEqual(stats["closed_count"], 0)


class SingletonTests(unittest.TestCase):
    """load() returns a cached AutoCloseService instance."""

    def test_load_returns_singleton(self):
        env = {
            "SUPABASE_URL": "http://localhost",
            "SUPABASE_SERVICE_ROLE_KEY": "test-key",
        }
        with patch.dict(os.environ, env, clear=False), \
                patch("supabase.create_client", return_value=MagicMock()):
            from backend.services import auto_close_service as acs_module
            with patch.object(acs_module, "create_client",
                              return_value=MagicMock()):
                # Reset any prior state so the test is order-independent.
                acs_module._instance = None
                first = acs_module.load()
                second = acs_module.load()

                self.assertIs(first, second)
                self.assertIs(acs_module.get_instance(), first)


if __name__ == "__main__":
    unittest.main()
