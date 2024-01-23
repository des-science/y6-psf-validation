echo "Processing $1"
pdf2ps $1 ${1%pdf}ps
ps2pdf ${1%pdf}ps $1
rm ${1%pdf}ps