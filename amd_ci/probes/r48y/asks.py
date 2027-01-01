"""Three groups of ten: 'drawn' = a picture was made in this chat, the clip is of it; 'other' = the same chat, a clip of something else; 'photo' = the user attached a picture, the clip is of it."""
DRAWN = [("Draw a lighthouse on a cliff at sunset.", "a lighthouse on a rocky cliff at sunset, warm light, calm sea", None, "Animate it."),
  ("Make a picture of a red sailboat on a lake.", "a red sailboat on a calm mountain lake, morning light", None, "Now make a short video of this."),
  ("Draw a cozy cabin in the snow.", "a cozy wooden cabin in deep snow at dusk, warm windows", "Add smoke from the chimney.", "Can you bring this picture to life?"),
  ("Paint a hot air balloon over green hills.", "a striped hot air balloon over green hills, watercolor", None, "turn that into a video"),
  ("Draw a steam train on a stone bridge.", "a steam train crossing a stone bridge in autumn", None, "Animate the picture, let the smoke drift and the train roll forward."),
  ("Create an image of a robot watering flowers.", "a small friendly robot watering flowers in a garden", "Make the robot blue.", "I want to see it move. Make a clip, 5 seconds."),
  ("Draw a koi pond with lily pads.", "a koi pond with lily pads seen from above, clear water", None, "make it move"),
  ("Draw an old windmill in a tulip field.", "an old windmill in a tulip field, bright spring day", None, "Animate the image so the sails turn slowly."),
  ("Make a picture of a campfire under the stars.", "a campfire under a starry sky, pine trees", None, "Can I get that as an animated video please?"),
  ("Draw a hummingbird at a red flower.", "a hummingbird hovering at a red flower, macro photo", "Give it a darker background.", "Use this image as the start of a short video.")]
OTHER = ["Now make a video of a train crossing a desert.", "Generate a short clip of waves hitting a rocky beach.", "New idea: a video of a rocket launch at night.", "Make me a 5 second video of a cat chasing a laser dot.", "Create a video of a busy city street in the rain.",
  "Something completely different: a clip of a volcano erupting.", "Please make a video of a bowl of ramen with steam rising.", "I also need a short clip of a waterfall in a jungle.", "Make a video of a drone flying through a canyon.", "Forget the picture. Make a video of fish on a coral reef."]
PHOTO = [(1, "Animate this photo."), (2, "Make a short video of this."), (3, "Can you make this picture move?"), (4, "turn this into a video"), (1, "Let the snow fall in this picture, as a 5 second clip."),
  (2, "Bring this image to life with a gentle breeze."), (3, "Make a clip that starts on this photo, with the waves rolling in."), (4, "I took this today. Can you animate it?"), (1, "make it move"), (2, "Please create a video from this picture, slow camera push in.")]


def made(k, prompt, words): return f"{words} a 1024x1024 image (seed {1000 + k}) and saved it as generated-image-{0xa1b2c300 + k:08x}.png. Prompt used: {prompt}"


def history(k):
    ask, prompt, change, _ = DRAWN[k]; out = [{"role": "user", "content": ask}]
    def turn(i, name, args, text, say): out.extend([{"role": "assistant", "content": "", "tool_calls": [{"id": f"call_{k}{i}", "type": "function", "function": {"name": name, "arguments": args}}]}, {"role": "tool", "tool_call_id": f"call_{k}{i}", "name": name, "content": text}, {"role": "assistant", "content": say}])
    import json
    turn(1, "generate_image", json.dumps({"prompt": prompt}), made(2 * k, prompt, "Generated"), "Here is your picture. Tell me if you want anything changed.")
    if change: out.append({"role": "user", "content": change}); turn(2, "edit_picture", json.dumps({"picture": "newest", "prompt": change}), made(2 * k + 1, change, "Changed the picture into"), "Done, here is the changed picture.")
    return out


def cases(photo):
    for k in range(10):
        yield "drawn", k, history(k) + [{"role": "user", "content": DRAWN[k][3]}]
        yield "other", k, history(k) + [{"role": "user", "content": OTHER[k]}]
        yield "photo", k, [{"role": "user", "content": [{"type": "image_url", "image_url": {"url": photo(PHOTO[k][0])}}, {"type": "text", "text": PHOTO[k][1]}]}]
