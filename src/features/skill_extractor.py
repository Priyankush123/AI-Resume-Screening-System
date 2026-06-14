class SkillExtractor:
    def __init__(self, skill_db):
        self.skills = set(skill_db)

    def extract(self, text):
        tokens = text.split()

        found = set()

        for token in tokens:
            if token in self.skills:
                found.add(token)

        for i in range(len(tokens)-1):
            bigram = tokens[i] + " " + tokens[i+1]
            if bigram in self.skills:
                found.add(bigram)

        return list(found)