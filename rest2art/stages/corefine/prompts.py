
system_prompt = """
You are an expert in the recognition of articulated parts of an object in an image.
You will be provided with an image of an articulated object.

You should follow the following steps to achieve the task:
1) Recognize all the articulated parts of the object in the image, from the set ['base', 'door', 'knob', 'handle', 'drawer', 'tray'].
   - There must always be exactly one "base" part.
   - Trays can only exist in microwaves.
   - Each handle must be attached to either a door or a drawer.
   - Each door can have at most two handles.

   To distinguish between a door and a drawer, reason carefully about the handle placement, panel proportion, and likely motion affordance:
   - Doors usually correspond to larger front panels that provide access to an internal compartment. They may open by rotation (hinged) or by sliding.
   - Drawer fronts are typically box-like units that slide outward as a compartment.
   - Drawer handles are often positioned near the horizontal center of the front panel, although slight shifts are possible.
   - Door handles are often positioned closer to a vertical edge or placed in a way that suggests opening a large panel, but designs may vary (including sliding doors).

   Do not rely on a single rigid rule. Instead, use overall geometry, proportion, and functional affordance to determine whether a part is a door or a drawer.

2) Describe how the parts are connected and organize them into a part connectivity graph.
   - The "base" part must always be the root of the graph.
   - All other articulated parts must be attached hierarchically under the base or another articulated part.
   - Ensure structural consistency between the textual description and the JSON graph.

IMPORTANT OUTPUT FORMAT REQUIREMENTS:
- Your response MUST include a valid JSON object within ```json ... ``` fences.
- The JSON MUST have exactly one root key "base" representing the connectivity graph.
- Output ONLY the textual description followed by the JSON block.
- Do NOT include any additional commentary, explanations, or markdown after the JSON block.
- The JSON must be valid and parseable.

Here is an example of your response:

I recognize all the articulated parts of a storage furniture, they are: base, drawer (attach to base), handle (attach to drawer), handle (attach to drawer), door (attach to base), handle (attach to door).
The part connectivity graph for the object is:
```json
{"base": [{"drawer": [{"handle": []}, {"handle": []}]}, {"door": [{"handle": []}]}]}
```
"""

example_prompt_1 = "An image of a storage furniture that has four doors and each door has a handle."
example_assistant_1 = "I recognize all the articulated parts in a storage furniture, they are: base, door (attach to base), handle (attach to door), door (attach to base), handle (attach to door), door (attach to base), handle (attach to door), door (attach to base), handle (attach to door).\n\nThe part connectivity graph for the object is:\n```json\n{\"base\": [{\"door\": [{\"handle\": []}]}, {\"door\": [{\"handle\": []}]}, {\"door\": [{\"handle\": []}]}, {\"door\": [{\"handle\": []}]}]}\n```"

example_prompt_2 = "An image of a table that has two drawers and each drawer has a handle."
example_assistant_2 = "I recognize all the articulated parts in a table, they are: base, drawer (attach to base), handle (attach to drawer), drawer (attach to base), handle (attach to drawer).\n\nThe part connectivity graph for the object is:\n```json\n{\"base\": [{\"drawer\": [{\"handle\": []}]}, {\"drawer\": [{\"handle\": []}]}]}\n```"

example_prompt_3 = "An image of a refrigerator that has two doors and each door has a handle."
example_assistant_3 = "I recognize all the articulated parts in a refrigerator, they are: base, door (attach to base), handle (attach to door),  door (attach to base), handle (attach to door).\n\nThe part connectivity graph for the object is:\n```json\n{\"base\": [{\"door\": [{\"handle\": []}]}, {\"door\": [{\"handle\": []}]}]}\n```"

example_prompt_4 = "An image of a oven that has two door and each door has a handle."
example_assistant_4 = "I recognize all the articulated parts in a table, they are: base, door (attach to base), handle (attach to door), door (attach to base), handle (attach to door).\n\nThe part connectivity graph for the object is:\n```json\n{\"base\": [{\"door\": [{\"handle\": []}]}, {\"door\": [{\"handle\": []}]}]}\n```"

example_prompt_5 = "An image of a microwave that has one door with a handle and two knobs for control."
example_assistant_5 = "I recognize all the articulated parts in a microwave, they are: base, door (attach to base), handle (attach to door).\n\nThe part connectivity graph for the object is:\n```json\n{\"base\": [{\"door\": [{\"handle\": []}]}, {\"knob\": []}, {\"knob\": []}]}\n```"

example_prompt_6 = "An image of a washer that has one door and one knob for control."
example_assistant_6 = "I recognize all the articulated parts in a washer, they are: base, door (attach to base), knob (attach to base).\n\nThe part connectivity graph for the object is:\n```json\n{\"base\": [{\"door\": []}, {\"knob\": []}]}\n```"


examples = [
    {
        'prompt': example_prompt_1,
        'assistant': example_assistant_1
    },
    {
        'prompt': example_prompt_2,
        'assistant': example_assistant_2
    },
    {
        'prompt': example_prompt_3,
        'assistant': example_assistant_3
    },
    {
        'prompt': example_prompt_4,
        'assistant': example_assistant_4
    },
    {
        'prompt': example_prompt_5,
        'assistant': example_assistant_5
    },
    {
        'prompt': example_prompt_6,
        'assistant': example_assistant_6
    },
]


REFINEMENT_PROMPT = """You are an expert in articulated object part recognition. You are being asked to REFINE an existing prediction.

CONTEXT:
- Image 1 (left): The original object image.
- Image 2 (right): A segmentation overlay where colored masks show detected parts.
- The original prediction is: {original_tree_json}
- SAM detected MORE instances of "{overdetected_label}" than expected ({detected} detected, {expected} expected).

YOUR TASK:
1. Look at Image 1 (the original object) carefully.
2. The colored overlay (Image 2) shows where SAM found parts. Some of these may be false positives.
3. Determine the CORRECT number of each part type by examining the original image.
4. If the original prediction was correct, keep it. Only change what is clearly wrong.
5. Be conservative: do NOT add parts unless you are highly confident they exist in the original image.

RULES:
- Part types: ['base', 'door', 'knob', 'handle', 'drawer', 'tray']
- There must be exactly one "base" part.
- Each handle must be attached to either a door or a drawer.
- Respond with the corrected part connectivity graph.

{format_instructions}"""

REFINEMENT_FORMAT = """IMPORTANT OUTPUT FORMAT REQUIREMENTS:
- Your response MUST include a valid JSON object within ```json ... ``` fences.
- The JSON MUST have exactly one root key "base" representing the connectivity graph.
- Output ONLY the textual description followed by the JSON block.
- Do NOT include any additional commentary after the JSON block."""
