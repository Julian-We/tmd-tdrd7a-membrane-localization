// Batch crop 256x256 regions from .nd files
// Opens each .nd file, shows a 256x256 selection, waits for you to place it,
// then crops and saves the result as TIFF in the output folder.

input  = "/Volumes/data_transfer/by MO/for JW/2025.09.17 Tdrd7a 24 hpf High Mag/3. TMD-Tdrd7a";
output = "/Volumes/data_transfer/by MO/for JW/2025.09.17 Tdrd7a 24 hpf High Mag/TMD_output";

boxSize = 256;

if (!File.exists(output))
    File.makeDirectory(output);

setOption("BlackBackground", true);
run("Close All");

list = getFileList(input);
for (i = 0; i < list.length; i++) {
    if (endsWith(toLowerCase(list[i]), ".nd"))
        processFile(input, output, list[i], boxSize);
}

run("Close All");
print("Done.");


function processFile(input, output, filename, boxSize) {

    path = input + File.separator + filename;
    run("Bio-Formats Importer", "open=[" + path + "] autoscale color_mode=Default " +
        "view=Hyperstack stack_order=XYCZT");

    // start with the box in the centre of the image
    x = maxOf(0, floor((getWidth()  - boxSize) / 2));
    y = maxOf(0, floor((getHeight() - boxSize) / 2));
    makeRectangle(x, y, boxSize, boxSize);

    waitForUser("Position the crop box",
        filename + "\n \nDrag the " + boxSize + "x" + boxSize + " box over the region of interest,\n" +
        "then click OK. (Drag from inside the box so the size is kept.)");

    // force the selection back to exactly boxSize x boxSize, in case it was resized
    if (selectionType() == -1)
        makeRectangle(x, y, boxSize, boxSize);
    getSelectionBounds(sx, sy, sw, sh);
    makeRectangle(sx, sy, boxSize, boxSize);

    run("Crop");

    // same file name, .tif extension, in the output folder
    base = filename;
    dot = lastIndexOf(base, ".");
    if (dot > 0)
        base = substring(base, 0, dot);
    saveAs("Tiff", output + File.separator + base + ".tif");

    close("*");
}
