import json

target_file = "/Users/josevillamizar/Documents/personal/universidad/PI3/TutorIA/antigravity_ai_project/docs/research_paper.tex"

with open(
    "/Users/josevillamizar/.gemini/antigravity/brain/f503e0c9-c077-4cc3-8fce-fceb4521d1b0/.system_generated/logs/transcript.jsonl",
) as f:
    for line in f:
        data = json.loads(line)
        if data.get("type") == "VIEW_FILE" and "content" in data:
            if target_file in data["content"] and "File Path:" in data["content"]:
                print("Found file view!")
                # Extract the actual content
                lines = data["content"].split("\n")
                with open("recovered_paper.tex", "w") as out:
                    for l in lines:  # noqa: E741
                        if (
                            l.startswith("The following code has been modified")
                            or l.startswith("File Path:")
                            or l.startswith("Total Lines:")
                            or l.startswith("Total Bytes:")
                            or l.startswith("Showing lines")
                            or l.startswith("Created At:")
                            or l.startswith("Completed At:")
                            or l.startswith("The above content shows the entire")
                        ):
                            continue
                        if ": " in l and l.split(":")[0].isdigit():
                            out.write(l.split(": ", 1)[1] + "\n")
                        else:
                            pass
