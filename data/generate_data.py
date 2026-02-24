from load_data import GeneratePicture, LoadData


H, W, C = 32, 32, 3
l_data = LoadData()
g_picture = GeneratePicture(H, W, C)

colors_df = l_data.load_rgb()

colors_df = colors_df.rename(columns={
    'Name': 'name',
    'Red (8 bit)': 'r',
    'Green (8 bit)': 'g',
    'Blue (8 bit)': 'b'
})

for item in colors_df.itertuples():
    g_picture.generate_picture([item.r, item.g, item.b], item.name)
