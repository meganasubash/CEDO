"""Keep verified prose readable without generating new claims."""
import re

from cedo.conversation import preserves_details


def without_heading(text, original):
    """Only remove a separate heading in a numbered sequence on the source page."""
    headings = {}
    for line in original.splitlines():
        heading = " ".join(line.split())
        match = re.fullmatch(r"(\d+(?:\.\d+)*)\.(\d+)\s+[A-Z][^.!?;:\d]{1,70}", heading)
        if match:
            headings[heading] = (match[1], int(match[2]))
    for heading, (prefix, index) in headings.items():
        if not text.startswith(heading + " "):
            continue
        if any((prefix, i) in headings.values() for i in (index - 1, index + 1)):
            return text[len(heading) + 1:]
    return text


def faithful_draft(source, draft, checks):
    """A shorter verification window can support a draft rejected on a whole page."""
    if not draft or draft == source or re.search(r'[\[\]<>"“”]', draft):
        return False
    if not preserves_details(source, draft) or not preserves_details(draft, source):
        return False
    return checks.supports(source, draft) and checks.supports(draft, source)
