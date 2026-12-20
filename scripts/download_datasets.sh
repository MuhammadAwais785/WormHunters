#!/bin/bash
set -e

cd "$(dirname "$0")/.."

mkdir -p datasets

echo "Downloading Facebook dataset..."
curl -fL --retry 3 -o datasets/facebook.txt.gz \
https://snap.stanford.edu/data/facebook_combined.txt.gz

echo "Downloading YouTube dataset..."
curl -fL --retry 3 -o datasets/youtube.txt.gz \
https://snap.stanford.edu/data/bigdata/communities/com-youtube.ungraph.txt.gz

echo "Extracting datasets..."
gzip -dc datasets/facebook.txt.gz > datasets/facebook.txt
gzip -dc datasets/youtube.txt.gz > datasets/youtube.txt

echo "Dataset statistics:"

for file in datasets/facebook.txt datasets/youtube.txt
do
    echo "-----------------------"
    echo "$file"

    awk '!/^#/ && NF >= 2 {
        nodes[$1] = 1
        nodes[$2] = 1
        edges++
    }
    END {
        print "Nodes:", length(nodes)
        print "Edges:", edges
    }' "$file"
done

echo "Datasets downloaded successfully."
