def highlight(text, skills):
    for s in skills:
        text = text.replace(s, f"<mark>{s}</mark>")
    return text