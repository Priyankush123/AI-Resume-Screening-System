import re

class HybridSkillEngine:
    def __init__(self, skill_db):
        self.skill_db = skill_db

    def extract(self, text):
        text = text.lower()
        found = set()

        for skill in self.skill_db:
            # strict word boundary match
            if re.search(rf"\b{re.escape(skill)}\b", text):
                found.add(skill)

        # remove too short garbage
        return [s for s in found if len(s) > 3][:20]