import requests

url = "http://127.0.0.1:8000/resolve"
data = {
    "text": """Set the rack in the oven. Heat to 325 degrees Fahrenheit.
Take a mixer bowl.
Place the butter in the bowl.
Place sugar in the bowl.
Beat the mixture on medium speed until it is very light.
Add vanilla.
Add one egg in the bowl.
Beat the mixture until smooth.
Reduce the mixer speed.
Add one third of the flour.
Beat the mixture again.
Add another egg.
Beat the mixture until smooth.
Stop the mixer.
Scrape the bottom of the bowl.
Scrape the sides of the bowl.
Add in another third of flour.
Beat the mixture.
After the flour is absorbed, add the final egg.
Beat the mixture until smooth.
Scrape the bottom of the bowl again.
Add the remaining flour.
Beat the mixture again.
Mix the mixture to batter.
Scrape the mixture into prepared pan.
Smooth the top.
Bake the mixture until the cake is well risen.
Cool the cake in the pan.
Unmold the cake onto a rack.
Slice the cake into pieces.
They will be hot.
"""
}

response = requests.post(url, json=data)
print(response.status_code)
print(response.json())