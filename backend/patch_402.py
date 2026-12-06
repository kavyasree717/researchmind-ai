from pathlib import Path

path = Path("app/services/llm.py")
content = path.read_text(encoding="utf-8")

old_block = """        except APIStatusError as error:
            message = _extract_error_message(error)
            status = error.status_code

            logger.warning(
                "API error status=%s provider=%s model=%s message=%s",
                status,
                provider,
                model_name,
                message[:300],
            )

            last_error = error

            if status in (401, 403):
                provider_failures.add(provider)

                logger.error(
                    "Authentication/permission failure for %s. "
                    "Skipping its remaining models for this request.",
                    provider,
                )

            continue"""

new_block = """        except APIStatusError as error:
            message = _extract_error_message(error)
            status = error.status_code

            logger.warning(
                "API error status=%s provider=%s model=%s message=%s",
                status,
                provider,
                model_name,
                message[:300],
            )

            last_error = error

            if status in (401, 403):
                provider_failures.add(provider)

                logger.error(
                    "Authentication/permission failure for %s. "
                    "Skipping its remaining models for this request.",
                    provider,
                )

            elif status == 402:
                # Payment required / credits exhausted.
                # This affects ALL models on this provider, not just one.
                seconds = _cooldown_seconds(message)

                _set_provider_cooldown(provider, seconds)

                provider_failures.add(provider)

                logger.error(
                    "Provider %s returned 402 (credits/quota exhausted). "
                    "All provider models skipped for %.0fs. "
                    "Message=%s",
                    provider,
                    seconds,
                    message[:300],
                )

            continue"""

if old_block in content:
    content = content.replace(old_block, new_block)
    path.write_text(content, encoding="utf-8")
    print("✓ Patched: 402 now triggers provider-wide cooldown + skip")
else:
    print("✗ Could not find exact APIStatusError block")
