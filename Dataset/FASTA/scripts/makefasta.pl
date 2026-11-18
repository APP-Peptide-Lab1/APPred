#!/usr/bin/perl

#use warnings;
#use strict;

$file=$ARGV[0];

#my $filename = 'c:\temp\test.txt';

open(FH, '<', $file) or die $!;
$c=1;
while(<FH>){
    print ">Fasta$c\n";
    print $_;
   $c++;
}
close(FH);
