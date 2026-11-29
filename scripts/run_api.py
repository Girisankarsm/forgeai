"""Start the API with the service settings loaded from the repository root."""

from forgeai.settings import get_settings


def main() -> None:
    import uvicorn

    settings = get_settings()
    uvicorn.run(
        "forgeai.api.main:app",
        host=settings.api_host,
        port=settings.api_port,
    )


if __name__ == "__main__":
    main()
