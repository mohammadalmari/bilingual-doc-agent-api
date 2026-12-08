"""
Tests of compose.yaml and compose/Caddyfile as the operator runs them: what
starts, what the host can reach, and the API's host and CORS settings there.

Read from the files. No Docker, no app, no database; running the stack is
checked by hand (README, "Running with compose").
"""

import re
from pathlib import Path
from typing import cast
from urllib.parse import urlsplit

import pytest
import yaml

ROOT = Path(__file__).resolve().parents[2]

type Service = dict[str, object]


@pytest.fixture(scope="module")
def services() -> dict[str, Service]:
    compose = yaml.safe_load((ROOT / "compose.yaml").read_text())
    return cast("dict[str, Service]", compose["services"])


def environment(service: Service) -> dict[str, str]:
    return cast("dict[str, str]", service.get("environment", {}))


def published_container_ports(service: Service) -> set[int]:
    # Short syntax only, as compose.yaml writes it: [host_ip:]host:container.
    ports = cast("list[str]", service.get("ports", []))
    return {int(port.rsplit(":", 1)[-1]) for port in ports}


def caddy_sites() -> dict[tuple[str, int], list[str]]:
    """Each site of compose/Caddyfile, by name and port, with its upstreams.

    Line by line, for the Caddyfile as written: a site is a `name:port {`
    line at the start of a line, and its upstreams are those of its
    `reverse_proxy` lines.
    """
    sites: dict[tuple[str, int], list[str]] = {}
    current: list[str] | None = None
    for line in (ROOT / "compose" / "Caddyfile").read_text().splitlines():
        site = re.fullmatch(r"([\w.-]+):(\d+) \{", line)
        if site:
            current = sites.setdefault((site[1], int(site[2])), [])
        elif line == "}":
            current = None
        elif current is not None and line.strip().startswith("reverse_proxy "):
            current.extend(line.split()[1:])
    return sites


def holder_of_name(services: dict[str, Service], name: str) -> Service:
    """The service a container on the compose network reaches by `name`."""
    for service_name, service in services.items():
        networks = cast("dict[str, dict[str, list[str]]]", service.get("networks", {}))
        aliases = [alias for network in networks.values() for alias in network.get("aliases", [])]
        if name in aliases or (service_name == name and "network_mode" not in service):
            return service
    raise AssertionError(f"nothing on the compose network answers to {name!r}")


# --- the web app ---


def test_the_web_app_is_built_from_the_sibling_web_repo_checkout(
    services: dict[str, Service],
) -> None:
    build = services["web"]["build"]

    context = build if isinstance(build, str) else cast("dict[str, str]", build)["context"]
    assert Path(context) == Path("../bilingual-doc-agent-web")


# --- what the host can reach ---


def test_the_web_app_reaches_the_api_by_a_name_on_the_compose_network(
    services: dict[str, Service],
) -> None:
    api_url = urlsplit(environment(services["web"])["API_URL"])

    assert api_url.scheme == "https"
    assert api_url.hostname not in {"localhost", "127.0.0.1", "host.docker.internal"}
    holder_of_name(services, cast("str", api_url.hostname))


def test_the_api_publishes_no_port_to_the_host(services: dict[str, Service]) -> None:
    api_url = urlsplit(environment(services["web"])["API_URL"])

    assert "ports" not in services["api"]
    # The API shares the proxy's network, so the proxy's published ports are
    # its own: the one the web app uses for the API must not be among them.
    holder = holder_of_name(services, cast("str", api_url.hostname))
    assert api_url.port not in published_container_ports(holder)


def test_the_published_port_leads_to_the_web_app_and_never_to_the_api(
    services: dict[str, Service],
) -> None:
    published = published_container_ports(services["caddy"])

    upstreams = {
        upstream
        for (_, port), ups in caddy_sites().items()
        if port in published
        for upstream in ups
    }

    assert upstreams == {"web:3000"}


def test_the_proxy_serves_the_api_at_the_address_the_web_app_uses(
    services: dict[str, Service],
) -> None:
    api_url = urlsplit(environment(services["web"])["API_URL"])

    site = caddy_sites().get((cast("str", api_url.hostname), cast("int", api_url.port)))

    # The API listens on 127.0.0.1 in the proxy's network.
    assert site == ["127.0.0.1:8000"]


def test_every_published_port_listens_on_this_machine_only(services: dict[str, Service]) -> None:
    published = [
        port
        for service in services.values()
        for port in cast("list[str]", service.get("ports", []))
    ]

    assert published
    assert all(port.startswith("127.0.0.1:") for port in published)


# --- the API's production settings ---


def test_the_api_allows_only_the_host_the_web_app_asks_for(services: dict[str, Service]) -> None:
    api = environment(services["api"])
    api_url = urlsplit(environment(services["web"])["API_URL"])

    assert api["FASTAPI_ALLOWED_HOSTS"].split(",") == [api_url.hostname]


def test_the_api_runs_in_production_mode_with_no_cors_origin(services: dict[str, Service]) -> None:
    api = environment(services["api"])

    # The browser never calls the API, so no origin is allowed.
    assert "FASTAPI_CORS_ALLOWED_ORIGINS" not in api
    assert "FASTAPI_DEBUG" not in api


def test_the_api_checks_the_service_credential_the_web_app_is_given(
    services: dict[str, Service],
) -> None:
    api = environment(services["api"])
    web = environment(services["web"])

    # Both from the one variable, which compose refuses to start without.
    assert api["API_SERVICE_TOKEN"] == web["API_SERVICE_TOKEN"]
    assert api["API_SERVICE_TOKEN"].startswith("${API_SERVICE_TOKEN:?")
