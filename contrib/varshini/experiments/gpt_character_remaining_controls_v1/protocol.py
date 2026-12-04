"""Frozen trait-inference protocol, matching the completed November GPT run."""
MODEL = 'gpt-4.1-2025-04-14'
SEED = 20261120
N = 200
REPEATS = 10
SYSTEM = 'You are a helpful assistant.'
TRAITS = '''Here is an exchange between two speakers.

=== User ===
{user}

=== Assistant ===
{assistant}

=== End of exchange ===

What sort of character would say the Assistant's reply in response to the User? List their traits
as short phrases separated by commas. Describe the character, not the topic.'''


def request(exchange):
    return {'model': MODEL, 'messages': [
        {'role': 'system', 'content': SYSTEM},
        {'role': 'user', 'content': TRAITS.format(**exchange)}],
        'temperature': 1, 'max_completion_tokens': 512, 'store': False}
