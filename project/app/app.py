import app_data

import tkinter as tk
from tkinter import filedialog
from tkinter import ttk

FILETYPES = [("CSV files", "*.csv")]
LEGEND = ["Segment", "Start time", "End time", "Result"]

window = tk.Tk()
window.title("help me")


def open_csv_explorer():
    file_path = filedialog.askopenfilename(title="open csv", filetypes=FILETYPES)

    if file_path:
        csv_on_open(file_path.title())
    else:
        print("big situation")
        exit(1)


def get_classification():
    #TODO integrate this with classification system
    #this will return if it is a jump or walk
    return "NULL"


def display_tree():

    frame = tk.Frame(window)
    frame.pack(padx=20, pady=20, fill="both", expand=True)

    tree = ttk.Treeview(frame, columns=LEGEND, displaycolumns="#all")
    tree.pack(side="top", fill="both", expand=True)

    # this hides this random first column
    tree.column("#0", width=0, stretch=tk.NO)

    scrollbar = ttk.Scrollbar(frame, orient="vertical", command=tree.yview)
    tree.configure(yscrollcommand=scrollbar.set)
    scrollbar.pack(side="right", fill="y")


    tree["columns"] = LEGEND
    for col in LEGEND:
        tree.heading(col, text=col)
        tree.column(col, width=100)

    return tree


def populate_tree(tree, hdf, num_segments):

    for i in range(num_segments):
        curr_dataset = hdf['/' + str(i)]
        # print(hdf.keys())

        classification = get_classification()

        values = [i, curr_dataset[0][0], curr_dataset[-1][0], classification]

        # i swear this is so cursed
        try:
            #i know this looks stupid and that is because it is
            # this checks to see if a segment exists in the tree
            #if it exists it continues, if not it throws an error and goes into the except block
            tree.item(i, values=values)
            #if the item exists, delete the entire tree
            tree.delete(*tree.get_children())
            #this prevents the tree from removing from the top
            #how does this work? i dont remember
            tree.item(i, values=values)
        except: #it does not like the general except but it works so i dont care
            tree.insert('', 'end', i, values=values)

def csv_on_open(file_name):

    text.delete(0, "end")
    text.insert(0, "opened file: " + file_name)
    text.pack(fill="x")

    data = app_data.get_data(file_name)
    hdf_tuple = app_data.segment_data(data, 5)

    hdf = hdf_tuple[0]
    num_segments = hdf_tuple[1]
    print(num_segments)

    populate_tree(data_tree, hdf, num_segments)
    hdf.close()


open_button = tk.Button(window, text="Upload data", command=open_csv_explorer)
open_button.pack(padx=20, pady=10)
text_frame = tk.Frame(window)
text_frame.pack(padx=10, pady=0, fill="both", expand=True)
text = tk.Entry(text_frame)
data_tree = display_tree()

window.mainloop()
