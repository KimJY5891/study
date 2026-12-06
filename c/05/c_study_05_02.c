#include <stdio.h>
#include <string.h> // 문자열 처리함수(strlen)를 위한 헤더파일
#include <ctype.h> // 문자 형태 판별 함수(isalpha, isdigit)를 위한 헤더  파일
#pragma warning(disable:4996)

void main() {
	int i, alp = 0, no = 0, et = 0;
	char s[20];
	printf("문자입력 : ");
	scanf("%s", &s);
	for (i = 0;i < strlen(s);i++) {//  strlen : 문자열 길이를 구하는 함수
		if (isalpha(s[i]))  // isalpha : 영문자 여부를 구하는 함수
			alp++;
		else if (isdigit(s[i])) // isdigit : 숫자 여부를 구하는 함수
			no++;
		else
			et++;
	}
	printf("알파벳 = %d \n", alp);
	printf("숫자 = %d \n", no);
	printf("기타 = %d \n", et);
}
/*
문자입력 : asdf456$%
알파벳 = 4
숫자 = 3
기타 = 2
*/
