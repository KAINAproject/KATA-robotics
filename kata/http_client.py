"""Direct JSON requests between KATA services on the module network."""
from .detection import ObservationUnavailable, TargetNotDetected
from http.client import HTTPConnection, HTTPException
import json
from urllib.parse import urlsplit


def request_json(method, url, payload=None, timeout=5):
    endpoint = urlsplit(url)
    if endpoint.scheme != "http" or not endpoint.hostname:
        raise ValueError(f"Invalid module endpoint {url}")
    path = endpoint.path or "/"
    if endpoint.query:
        path += "?" + endpoint.query
    body = None if payload is None else json.dumps(payload, allow_nan=False).encode()
    connection = HTTPConnection(endpoint.hostname, endpoint.port, timeout=timeout)
    try:
        connection.request(method, path, body, {"Content-Type": "application/json"})
        response = connection.getresponse()
        data = response.read()
        if not 200 <= response.status < 300:
            try:
                detail = json.loads(data).get("error")
            except (ValueError, AttributeError):
                detail = None
            if isinstance(detail, dict):
                code = detail.get("code")
                if code == "target_not_detected":
                    raise TargetNotDetected(detail["source"], detail["attempts"])
                if code == "observation_unavailable":
                    raise ObservationUnavailable(detail["message"])
                if code == "stopped":
                    raise InterruptedError(detail["message"])
                raise RuntimeError(f"{endpoint.hostname}: {detail.get('message', code)}")
            raise RuntimeError(f"{method} {url} returned HTTP {response.status}: {data.decode(errors='replace')}")
    except InterruptedError:
        raise
    except (HTTPException, OSError) as exc:
        raise RuntimeError(f"{method} {url} failed: {exc}") from exc
    finally:
        connection.close()
    result = json.loads(data)
    if not isinstance(result, dict):
        raise ValueError(f"{method} {url} returned a non-object response")
    return result
