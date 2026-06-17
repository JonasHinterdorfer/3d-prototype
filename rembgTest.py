from rembg import remove

with open("images/2d/room.png", "rb") as inp:
    data = inp.read()

result = remove(data,  only_mask=True)

with open("output.png", "wb") as out:
    out.write(result)